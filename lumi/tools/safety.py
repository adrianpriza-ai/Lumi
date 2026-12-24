"""Command safety classification.

This is a *guardrail*, not a sandbox. Shell is a Turing-complete language and no
amount of pattern matching makes ``sh -c`` safe to hand to a language model.
What this module does buy you:

* a hard ``DENY`` list for the commands that destroy machines, so a prompt
  injection or a hallucinated command cannot reboot, reformat, or escalate;
* a ``CONFIRM`` tier for anything that destroys or overwrites state — deleting,
  clobbering a file that already exists, writing outside the workspace — so a
  mistake becomes a two-tap undo in the chat instead of a filesystem incident.
  *Creating* something new inside the project just runs; it costs the owner
  nothing to redo and nothing to keep;
* path zoning, so writes stay inside the configured workspace;
* timeouts and output caps, applied by the shell tool on top of this.

If you need a hard boundary, run the bot inside a container or under a
dedicated unprivileged user. See TOOLS.md, section "Threat model".

Most of the policy is a ``(regex, tier, reason)`` triple in one of the tables
below, so it stays auditable on one screen and testable case by case. The
exceptions are the *structural* checks in :func:`explain` — ``cd`` tracking,
quoted-string extraction, redirect targets — which read the token stream rather
than the raw text because those are the places a pattern alone gets fooled.

:class:`Mode` sits on top of the tiers: how much a CONFIRM costs the owner a
tap is a dial the owner turns, not a property of the command. The deny tier is
not on that dial (one exception, below) — those rules exist so a hallucinated
or injected command cannot destroy the machine, and no mode re-litigates that.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple, TypeAlias

from ..util.log import get_logger

log = get_logger(__name__)


class Tier(StrEnum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(slots=True)
class Verdict:
    tier: Tier
    reason: str = ""
    rule: str = ""

    @property
    def blocked(self) -> bool:
        return self.tier is Tier.DENY

    @property
    def needs_approval(self) -> bool:
        return self.tier is Tier.CONFIRM

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.tier.value.upper()}: {self.reason}" if self.reason else self.tier.value


class Mode(StrEnum):
    """How much asks before it runs.

    ``default`` — the tier decides: creating runs, mutating asks, destroying
    refuses. ``accept-edits`` — file writes inside the project stop asking
    (creating, overwriting, redirecting into a file), so an editing session
    does not become a tapping session; everything destructive still asks.
    ``bypass`` — nothing asks. ``bypass-sudo`` — bypass plus the one deny the
    dial is allowed to move: ``sudo``/``su`` run like everything else. Every
    other deny survives every mode, in every mode — those rules are the guard
    against a hallucinated or injected command destroying the machine, and
    convenience is not a reason to lift them.
    """

    DEFAULT = "default"
    ACCEPT_EDITS = "accept-edits"
    BYPASS = "bypass"
    BYPASS_SUDO = "bypass-sudo"


MODES: tuple[Mode, ...] = (Mode.DEFAULT, Mode.ACCEPT_EDITS, Mode.BYPASS, Mode.BYPASS_SUDO)

#: The CONFIRM rules :class:`Mode.ACCEPT_EDITS` waves through: writes inside
#: the project (overwrite, redirect, or just outside the workspace). Deleting,
#: signalling, git history, package management, the write-then-run gate and
#: unfollowable targets still ask, as do writes into the home directory or
#: outside the project.
ACCEPT_EDITS_RULES: frozenset[str] = frozenset(
    {"redirect-write", "overwrite:existing", "zone:outside-workspace"}
)


def parse_mode(value: str | Mode | None) -> Mode:
    """*value* as a :class:`Mode`, falling back to :attr:`Mode.DEFAULT`.

    ``None`` and ``""`` mean "unset" and return the default. An unknown string
    is logged and answered with the default rather than raised, because the
    mode is read on every tool call and one typo in config.toml should cost a
    warning, not the bot. ``validate()`` in config.py reports the same typo
    properly at startup.
    """
    if value is None:
        return Mode.DEFAULT
    if isinstance(value, Mode):
        return value
    text = str(value).strip().lower()
    if not text:
        return Mode.DEFAULT
    try:
        return Mode(text)
    except ValueError:
        log.warning("unknown permission mode %r, using %r", value, Mode.DEFAULT.value)
        return Mode.DEFAULT


# --------------------------------------------------------------------------- #
# Rule tables
# --------------------------------------------------------------------------- #

DenyRule: TypeAlias = tuple[re.Pattern[str], str]
ConfirmRule: TypeAlias = tuple[re.Pattern[str], str]

#: Unrecoverable or privilege-escalating. Never runs, not even with approval.
#: The two privilege-escalation entries are named constants so
#: :class:`Mode.BYPASS_SUDO` can lift exactly them and nothing else: that
#: mode's whole point is ``sudo`` runs like everything else. Tuple identity
#: (not the pattern text) is the key, so the frozenset below must hold the
#: same objects as this table.
SUDO_RULE: DenyRule = (
    # Also anchored after `(`, `{` and a backtick: a subshell, a brace group
    # and a command substitution all start a fresh command the shell will
    # run, and `env sudo ...` is caught structurally below.
    re.compile(r"(^|[;&|(`{]\s*)(sudo|doas|pkexec)\b", re.IGNORECASE),
    "privilege escalation",
)
SU_RULE: DenyRule = (
    re.compile(r"(^|[;&|(`{]\s*)su\b(?!\w)", re.IGNORECASE),
    "privilege escalation via su",
)
PRIVILEGE_RULES: frozenset[DenyRule] = frozenset({SUDO_RULE, SU_RULE})

#: The programs those two rules refuse, by name. The rules match them only at
#: the start of a line or after a separator, so a delegating wrapper hides the
#: privilege escalation from the regex layer — ``env sudo useradd x`` names
#: ``env`` to the table. The segment walk judges the *unwrapped* program, and
#: any segment whose effective program is one of these is denied the same way.
PRIVILEGE_PROGRAMS: frozenset[str] = frozenset({"sudo", "doas", "pkexec", "su"})

DENY_RULES: list[DenyRule] = [
    # The fork bomb under any trigger character and any quoting: `:(){ :|:& };:`
    # and `.(){ .|.&\};.` are the same program. Empty parens plus a pipe plus a
    # background job is the shape; the trailing trigger need not be a colon.
    (re.compile(r"\(\s*\)\s*\{[^}]*\|[^}]*&[^}]*\}"), "fork bomb"),
    (
        re.compile(
            r"\b(curl|wget|fetch|iwr|invoke-webrequest)\b[^|;]{0,300}\|\s*(sudo\s+)?(ba|z|k|da|fi|a)?sh\b",
            re.IGNORECASE,
        ),
        "piping a download straight into a shell",
    ),
    (
        re.compile(
            r"\b(curl|wget)\b[^|;]{0,200}\|\s*(sudo\s+)?(python[23]?|perl|ruby|node)\b",
            re.IGNORECASE,
        ),
        "piping a download straight into an interpreter",
    ),
    (
        re.compile(r"\b(mkfs(\.\w+)?|fdisk|sfdisk|parted|wipefs|shred|blkdiscard)\b"),
        "filesystem or disk destruction",
    ),
    (
        re.compile(r"\bdd\b[^;]*\bof\s*=\s*/dev/", re.IGNORECASE),
        "writing directly to a device with dd",
    ),
    (
        re.compile(r"(>>?|>)\s*/dev/(sd|hd|vd|xvd|nvme|disk|mmcblk|loop)"),
        "writing to a raw block device",
    ),
    (
        re.compile(
            r"\b(shutdown|reboot|poweroff|halt|systemctl\s+(poweroff|reboot|halt))\b", re.IGNORECASE
        ),
        "power state change",
    ),
    (re.compile(r"\binit\s+[06]\b"), "power state change via init"),
    SUDO_RULE,
    SU_RULE,
    (re.compile(r"\bchmod\b[^;]*[ugoa]*\+s\b"), "setting the setuid/setgid bit"),
    (
        re.compile(r"\b(rm|unlink)\b[^;]*\s(/|/\*|~|\$HOME|\$PWD)\s*($|[;&|])"),
        "recursive delete of /, ~ or $PWD",
    ),
    (
        re.compile(r"\brm\b[^;]*(-{1,2}[\w-]*[rf][\w-]*)[^;]*/\s*($|[;&|])"),
        "recursive force-delete of /",
    ),
    (re.compile(r"\brm\b[^;]*--no-preserve-root\b"), "removing the root safeguard from rm"),
    (re.compile(r"\b(rm|shred|truncate)\b[^;]*/\s*$"), "recursive delete of the filesystem root"),
    # `find / -delete` walks the whole tree and unlinks as it goes, which is the
    # same outcome as `rm -rf /` with a plausible-looking command line. Order
    # varies in the wild, so match both arrangements. Note there is no word
    # boundary after the root path: `/` is not a word character, so `\b` there
    # can never match and the rule would silently never fire.
    # The first arrangement is two lookahead scans rather than one rule with
    # two `[^;]*` spans in sequence: chained, every `-exec` in a long command
    # re-scanned the whole rest of the line and a 200k-character command
    # stalled `classify` for ~15 s on the event loop.
    (
        re.compile(
            r"(?:\bfind\b(?=[^;]*-(?:delete|exec|execdir)\b)(?=[^;]*\s/(?:/|\*|\s*(?:$|[;&|])))"
            r"|\bfind\b\s+(/\*|/|~|\$HOME)(\s|$)[^;]*-(?:delete|exec|execdir)\b)"
        ),
        "find deleting or executing across a root directory",
    ),
    (
        re.compile(
            r"\b(chown|chmod)\b[^;]*\s-{1,2}[a-zA-Z-]*[Rr][a-zA-Z-]*\b[^;]*\s/(/|\*|\s*($|[;&|]))"
        ),
        "recursive ownership or permission change on /",
    ),
    (re.compile(r"\b(history\s+-c\b|\brm\b[^;]*\.(bash|zsh)_history\b)"), "clearing shell history"),
    (re.compile(r"\bcrontab\s+-r\b|\brm\b[^;]*/etc/cron"), "removing scheduled jobs"),
    (re.compile(r"\bsetenforce\s+0\b"), "disabling SELinux"),
    (
        re.compile(r"\biptables\b[^;]*\s-F\b|\bufw\b\s+(disable|reload)\b"),
        "flushing firewall rules",
    ),
    (
        re.compile(r"\b(insmod|rmmod|modprobe|sysctl\s+-w)\b"),
        "loading kernel modules or writing kernel parameters",
    ),
    (re.compile(r"\b(umount)\b|\bmount\b[^;]*(\s-o\s|\s--bind\b)"), "changing the mount table"),
    (re.compile(r"\bkill\b\s+(-\S+\s+)*1\s*($|[;&|])"), "killing pid 1"),
    (
        re.compile(r"\b(docker|podman)\b[^;]*\s-v\s+/:\S"),
        "bind-mounting the host root into a container",
    ),
    # A reverse shell is what an injected command actually wants: this bot runs
    # with the owner's network access and no secrets in the env, which is enough.
    (re.compile(r"/dev/(tcp|udp)/[\d.]+/\d+"), "opening a reverse-shell socket"),
    (
        re.compile(r"\b(nc|ncat|netcat)\b[^;]*\s-[a-z]*e\b", re.IGNORECASE),
        "netcat with an executable payload",
    ),
    (re.compile(r"\bsocat\b[^;]*\b(exec|system):", re.IGNORECASE), "socat spawning a shell"),
    # `core.pager`, `core.sshCommand` and friends run on the *next* git command,
    # so this is code execution that outlives the invocation that set it.
    (
        re.compile(r"\bgit\b[^;]*\bconfig\b[^;]*(--global|--system|--file\b|-f\s)"),
        "writing persistent git configuration",
    ),
    (
        re.compile(r"\b(git|svn|hg)\b[^;]*\b(push|commit|apply|rebase)\b[^;]*--force\b"),
        "force-pushing over a shared ref",
    ),
]

#: Mutates state. Allowed, but the owner taps Confirm first.
CONFIRM_RULES: list[ConfirmRule] = [
    (re.compile(r"\brm\b"), "deleting files"),
    (re.compile(r"\btruncate\b"), "truncating a file"),
    (re.compile(r"\b(sed|perl|ruby)\b[^;]*(\s-i\b|--in-place)"), "in-place edit"),
    (re.compile(r"\b(chmod|chown|chgrp|chattr)\b"), "changing permissions or ownership"),
    (re.compile(r"\b(kill|pkill|killall)\b"), "signalling processes"),
    (
        re.compile(r"\b(systemctl|service)\b[^;]*\b(stop|restart|reload|disable|enable)\b"),
        "service control",
    ),
    (
        re.compile(
            r"\bgit\b[^;]*\b(clean\s+-[a-z]*[fdxd]|reset\s+--hard|push\b.*--force(?!-with-lease)"
            r"|checkout\s+--\s+\.|restore\s+\.|branch\s+-D|reflog\s+expire)\b"
        ),
        "discarding git work",
    ),
    (
        re.compile(r"\b(npm|pnpm|yarn|bun)\b[^;]*\b(uninstall|publish|add)\b"),
        "changing installed packages",
    ),
    (
        re.compile(r"\b(pip[0-9]?|uv|poetry|pipenv)\b[^;]*\b(uninstall|install|sync|add)\b"),
        "changing the Python environment",
    ),
    (
        re.compile(
            r"\b(apt|apt-get|dnf|yum|pacman|apk)\b[^;]*\b(install|remove|purge|upgrade|update)\b"
        ),
        "system package management",
    ),
    (
        re.compile(r"\b(tar|unzip|7z)\b[^;]*\s-x[a-zA-Z]*\b|\bunzip\b|\bgunzip\b"),
        "extracting an archive can overwrite files",
    ),
    (re.compile(r"\bdd\b"), "raw device copy"),
    (
        re.compile(r"\b(curl|wget)\b[^;]*\s(-O|--output|--output-document|-o\s)\b"),
        "downloading to a file",
    ),
    (
        re.compile(r"\b(gh|glab|hub)\b[^;]*\b(pr|issue|merge|release|repo)\b"),
        "touching remote repositories",
    ),
    (
        re.compile(r"\bgit\b[^;]*\b(commit|push|merge|rebase|cherry-pick|tag|gc|repaint)\b"),
        "changing git history or the working tree",
    ),
    (re.compile(r"\brmdir\b"), "removing a directory"),
    (
        re.compile(r"\bfind\b[^;]*\s-(delete|exec|execdir|ok|okdir)\b"),
        "find is about to unlink or rewrite what it finds",
    ),
    (
        re.compile(r"\|\s*xargs\b[^|;]*\b(rm|mv|cp|shred|dd|truncate|chmod|chown)\b"),
        "xargs is about to run a destructive command",
    ),
    # A file being executed later is still a write. These are the ones that
    # quietly become persistence: a profile line, a git hook, a unit file.
    (re.compile(r"\b(crontab|at|systemd-run|launchctl\s+load)\b"), "scheduling a job to run later"),
    (
        re.compile(r"\b(docker|podman)\b[^;]*\b(volume|network|system)\b[^;]*\b(rm|prune)\b"),
        "removing container volumes or networks",
    ),
    (
        re.compile(
            r"\b(terraform|pulumi|ansible-playbook|helm|kubectl|aws|gcloud|az)\b[^;]*"
            r"\b(apply|destroy|delete|upgrade|rollout|terminate|delete-db|revoke)\b"
        ),
        "changing deployed or cloud infrastructure",
    ),
    (
        re.compile(
            r"\b(redis-cli|mongosh|mongo|psql|mysql|sqlite3)\b[^;]*\b(DROP|TRUNCATE|FLUSHALL|FLUSHDB)\b",
            re.IGNORECASE,
        ),
        "destructive database statement",
    ),
    (re.compile(r"\bopenssl\b[^;]*\b(genrsa|genpkey)\b"), "generating a private key"),
    (re.compile(r"\bssh-keygen\b[^;]*(\s-f\s|\s-R\s)"), "overwriting or removing an ssh key"),
    (
        re.compile(
            r"\b(systemctl|service|initctl|rc-service)\b[^;]*\b(set-default|isolate|mask)\b"
        ),
        "changing service defaults",
    ),
    (
        re.compile(r"\b(export|set)\b[^;]*\b(LD_PRELOAD|LD_LIBRARY_PATH|BASH_ENV|ENV=)\b"),
        "changing how programs are loaded",
    ),
    (re.compile(r"\bchattr\b[^;]*\s\+[ai]"), "setting an immutable or append-only attribute"),
]

#: Interpreters that must never appear on the right of a pipe.
PIPE_TARGETS: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "csh",
        "tcsh",
        "fish",
        "python",
        "python2",
        "python3",
        "perl",
        "ruby",
        "node",
        "deno",
        "bun",
    }
)

#: Paths the operating system owns. Mutating anything here is a hard deny.
SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/bin",
    "/sbin",
    "/usr",
    "/boot",
    "/lib",
    "/lib64",
    "/dev",
    "/proc",
    "/sys",
    "/var/lib",
    "/var/spool",
    "/var/log",
    "/root",
    "/opt",
    "/srv",
    "/System",
    "/Library",
    "/Applications",
    "C:\\Windows",
    "C:\\Program Files",
    "C:\\Program Files (x86)",
)

#: For these, only the *last* path operand is a write target; the earlier ones
#: are sources being read. Getting this wrong would make ``cp /etc/x .`` look
#: like a write to /etc, so it is worth spelling out.
DESTINATION_LAST_COMMANDS: frozenset[str] = frozenset(
    {"cp", "mv", "ln", "install", "rsync", "gcp", "ditto", "tar"}
)

#: Files that grant code execution or hold credentials. Mutating one of these is
#: a hard deny even inside the home directory: these are the files an attacker
#: (or a hallucinating model) reaches for, and Lumi's whole point is that its
#: state lives under the project directory instead.
PROTECTED_BASENAMES: frozenset[str] = frozenset(
    {
        ".bashrc",
        ".bash_profile",
        ".bash_logout",
        ".bash_aliases",
        ".profile",
        ".zshrc",
        ".zshenv",
        ".zprofile",
        ".zlogin",
        ".zlogout",
        ".kshrc",
        ".cshrc",
        ".login",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".gitconfig",
        "authorized_keys",
        "known_hosts",
        "id_rsa",
        "id_ed25519",
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
        ".docker",
    }
)

#: Directories *inside* the workspace that still hand code execution to
#: something else. They are checked even though the project zone would wave them
#: through, because a hook file is a program that git runs on the owner's
#: machine the next time they type ``git commit``.
PROTECTED_SUBPATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        (".git", "hooks"),
        (".git", "config"),
        (".config", "gh"),
        (".vscode", "tasks.json"),
        # The user-level MCP table names the command the web provider spawns.
        # It is outside the project, so the write zone already asks; naming it
        # here makes the answer a deny rather than a tap.
        (".agents", "mcp.json"),
        # Per-chat bot state, not workspace material. Writing one plants
        # persistent instructions in a *different* chat's system prompt
        # (memory is rendered untagged unless the provenance tag is there)
        # or forges the history replay, and reading one hands over another
        # chat's curated memory. Finding A.
        ("data", "memory"),
        ("data", "history"),
    }
)

#: Project files that change what the bot will run. They are inside the default
#: write root, so only this list stops a write: whitelist.json hands out tools,
#: .mcp.json names a local command to spawn, mcp-trust.json approves it (writing
#: one is self-approval), and config.toml decides the write roots and deny rules.
PROTECTED_PROJECT_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("data", "whitelist.json"),
        ("data", "mcp-trust.json"),
        (".mcp.json",),
        ("config.toml",),
        ("config.local.toml",),
        # The model catalogs: literal provider keys live in them (the read
        # side is the secret-read deny below). The write tap keeps the model
        # from planting or replacing one — a catalog it wrote could point a
        # later /model switch at an endpoint of its choosing.
        (".models.json",),
        ("models.json",),
        # The tracked example template: no real keys by design, but a pasted
        # credential is one lazy edit away, so it stays behind the same tap.
        (".models.json.example",),
        # OAuth bearer tokens for the owner's MCP-connected accounts, one file
        # per server. Writing one plants a token the web provider will send on
        # the owner's behalf; matched as a prefix so every file under the
        # directory is covered, whatever it is called.
        (".mcp-tokens",),
    }
)

#: Writable on purpose, but read back into every chat's system prompt, so a
#: silent write would be a persistent prompt-injection sink. Skills are the
#: model's to maintain, so the first write asks instead of being refused.
#: PERSONALITY.md is the same shape at the project root. See tools/skills.py.
APPROVAL_SUBPATHS: frozenset[tuple[str, ...]] = frozenset(
    {("data", "skills"), ("data", "agents"), ("PERSONALITY.md",)}
)

#: Files whose *contents* are credentials. The write guards above protect
#: files because changing them changes what the machine does; this list
#: protects files because *reading* one hands the model exactly what the
#: child-env scrub in ``run_shell`` exists to hide — ``cat .env`` needs no
#: write at all to defeat that control. Deliberately a different set from
#: :data:`PROTECTED_BASENAMES`: a login file like ``.bashrc`` is dangerous to
#: write and boring to read, while ``.env`` is the other way round.
SECRET_FILE_BASENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".mcp.json",
        "config.local.toml",
        "whitelist.json",
        # The model catalogs carry literal API keys (a provider entry's
        # apiKey/apiKeys), in the project's hidden file and the owner's
        # ~/.config/lumi — reading one is reading a credential store. The
        # tracked example template is denied too: placeholders by design,
        # but a real key pasted into it must not become readable.
        "models.json",
        ".models.json",
        "models.example.json",
        ".models.json.example",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        # Credential-shaped under an ordinary-looking name: an auth bundle, a
        # token dump, a credentials export — same contents, no dotenv spelling
        # for the suffix list to catch (R19).
        "credentials.json",
        "credentials.yaml",
        "credentials.yml",
        "token.txt",
        "token.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "auth.json",
    }
)

#: Key material, named by extension because the issuer decided the basename.
SECRET_FILE_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx", ".keystore")

#: Private-key stems: a rotated or backed-up key keeps the name with a
#: suffix — ``id_rsa.old``, ``id_ed25519.bak`` (R19). The public half ends
#: in ``.pub`` and stays readable; it is published by definition.
PRIVATE_KEY_STEMS: frozenset[str] = frozenset({"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"})

#: System files that hold credentials under names that look ordinary. A
#: read-only command may read a system path — ``cat /etc/passwd`` is fine —
#: but these three are the password hashes and the sudo policy, and reading
#: them hands the model something it should never see.
SYSTEM_SECRET_PATHS: frozenset[str] = frozenset(
    {
        "/etc/shadow",
        "/etc/gshadow",
        "/etc/sudoers",
    }
)

#: Directories whose *contents* are credentials whatever the file is called.
#: ~/.aws/credentials and ~/.ssh/config hold live secrets under names that give
#: nothing away, so the basename list above never sees them. Naming the
#: directory catches every file inside it, at any depth.
CREDENTIAL_DIRS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
        ".docker",
        # OAuth refresh/access tokens for the owner's MCP accounts, one file
        # per server under an ordinary-looking name (github.json): the
        # basename lists above never see them (F2).
        ".mcp-tokens",
    }
)

#: Commands that only read. These may touch SYSTEM_PREFIXES without a prompt.
#: Anything not listed here is treated as mutating: guessing wrong in the safe
#: direction costs a confirmation tap, guessing wrong the other way costs data.
#
#: The list is a heuristic and it has to be, because "reads only" is a property
#: of the arguments as much as the program: ``find`` is read-only until someone
#: hands it ``-delete``. :data:`READ_ONLY_UNLESS` covers the flags that change
#: that, and an unrecognised program is treated as mutating.
READ_ONLY_COMMANDS: frozenset[str] = frozenset(
    {
        "cat",
        "less",
        "more",
        "head",
        "tail",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "ls",
        "dir",
        "vdir",
        "stat",
        "file",
        "wc",
        "find",
        "fd",
        "tree",
        "du",
        "df",
        "readlink",
        "echo",
        "printf",
        "date",
        "whoami",
        "id",
        "groups",
        "uname",
        "hostname",
        "which",
        "type",
        "command",
        "env",
        "printenv",
        "ps",
        "top",
        "htop",
        "uptime",
        "free",
        "lscpu",
        "lsmem",
        "lsblk",
        "lsof",
        "pwd",
        "realpath",
        "basename",
        "dirname",
        "md5sum",
        "sha256sum",
        "xxd",
        "od",
        "jq",
        "sort",
        "uniq",
        "cut",
        "tr",
        "nl",
        "seq",
        "yes",
        "sleep",
        "test",
        "column",
        "diff",
        "awk",
        "sed",
        "man",
        "help",
        "history",
        "true",
        "false",
        "ping",
        "dig",
        "host",
        "getent",
        "locale",
        "tty",
        "who",
        "w",
    }
)

#: A read-only program stops being read-only when it is given one of these.
#: ``find . -name '*.pyc' -delete`` reads the tree and then unlinks every match,
#: and the only way to tell is to look at the arguments. An empty set would mean
#: "always mutating", but nothing else needs it: programs like ``tee`` and ``dd``
#: are simply absent from :data:`READ_ONLY_COMMANDS` in the first place.
READ_ONLY_UNLESS: dict[str, frozenset[str]] = {
    "find": frozenset(
        {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fls", "-fprint", "-fprintf"}
    ),
}

#: Programs that hand their arguments to something else, so the arguments are
#: not really arguments. ``find -exec rm`` and ``xargs rm`` are two spellings of
#: the same delete, and a rule written for one misses the other. ``nice`` and
#: its scheduling siblings run the named program unchanged, so leaving them out
#: let ``nice bash -c '...'`` land on ``nice`` as the judged program with the
#: script behind it never tokenised; ``command`` and ``builtin`` do the same
#: from inside the read-only list. ``busybox`` is the same shape from the
#: other side: it runs the named applet unchanged, so without it the stop
#: token is ``busybox`` itself and ``busybox awk 'BEGIN{... > "/etc/X"}'``
#: judges nothing (R10).
DELEGATING_COMMANDS: frozenset[str] = frozenset(
    {
        "xargs",
        "parallel",
        "env",
        "timeout",
        "nohup",
        "stdbuf",
        "nice",
        "ionice",
        "setsid",
        "taskset",
        "flock",
        "command",
        "builtin",
        "time",
        "strace",
        "chrt",
        "numactl",
        "watch",
        "exec",
        "setarch",
        "busybox",
        "busybox64",
    }
)

#: Flags of a delegating command that swallow the *next* token as their value.
#: The skip loop in :func:`_interpreter_index` eats flags and digits, so
#: ``env -u FOO bash -c '...'`` stopped at ``FOO``, unwrapped to program
#: ``FOO``, and the script behind it was never re-tokenised while env ran it.
#: A value that looks like a name has to be skipped together with its flag.
_DELEGATOR_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset({"-c", "-n", "--class", "--nice"}),
    "taskset": frozenset({"-c", "--cpu-list"}),
    "flock": frozenset({"-w", "--wait", "-E", "--conflict-exit-code", "-T", "--timeout"}),
    "strace": frozenset({"-e", "-o", "-p", "-s"}),
    "chrt": frozenset({"-R", "--rr-interval", "-N", "--nid"}),
    "numactl": frozenset(
        {"-C", "-M", "-N", "-P", "--cpunodebind", "--membind", "--interleave", "--physcpubind"}
    ),
    "watch": frozenset({"-n", "--interval"}),
    "parallel": frozenset(
        {
            "-S",
            "--sshlogin",
            "--sshloginfile",
            "-a",
            "--arg-file",
            "-d",
            "--delimiter",
            "--arg-sep",
            "--colsep",
            "-I",
            "--replace-str",
            "-j",
            "-N",
            "-P",
            "--jobs",
            "--joblog",
            "--results",
            "--tmpdir",
            "--workdir",
            "--wd",
        }
    ),
    "xargs": frozenset(
        {
            "-I",
            "-d",
            "-E",
            "-L",
            "-s",
            "-n",
            "-P",
            "-a",
            "--max-args",
            "--max-procs",
            "--arg-file",
        }
    ),
}

#: Programs that take a script as an argument, where a path inside a quoted
#: string is something the program will actually open. ``python3 -c "open(
#: '/etc/passwd','w')"`` names no path token at all, so without this the write
#: is invisible to the zone check.
INTERPRETERS: frozenset[str] = frozenset(
    {
        "python",
        "python2",
        "python3",
        "node",
        "deno",
        "bun",
        "perl",
        "ruby",
        "php",
        "lua",
        "sh",
        "bash",
        "zsh",
        "ksh",
    }
)

#: Interpreter flags whose following token is inline code or a module name, not
#: a script path. Without this, ``python3 -c "print(1)"`` would look like an
#: execution of a file called ``print(1)`` and ``python3 -m pytest`` like one
#: called ``pytest``.
INTERPRETER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "sh": frozenset({"-c", "-o"}),
    "bash": frozenset({"-c", "-o"}),
    "zsh": frozenset({"-c", "-o"}),
    "ksh": frozenset({"-c"}),
    "dash": frozenset({"-c"}),
    "python": frozenset({"-c", "-m", "-W", "-X", "-Q"}),
    "python2": frozenset({"-c", "-m", "-W", "-X"}),
    "python3": frozenset({"-c", "-m", "-W", "-X"}),
    "node": frozenset({"-e", "-p", "-r", "--eval", "--print", "--require", "--import", "--loader"}),
    "deno": frozenset({"-e", "--eval"}),
    "bun": frozenset({"-e", "--eval", "--require"}),
    "perl": frozenset({"-e", "-E", "-M", "-m", "-I"}),
    "ruby": frozenset({"-e", "-r", "-I"}),
    "php": frozenset({"-r", "-f"}),
    "lua": frozenset({"-e", "-l"}),
}

#: Interpreter flags whose value is *code the interpreter will run*, as opposed
#: to :data:`INTERPRETER_VALUE_FLAGS`, which also carries flags whose value is a
#: module name or an option. After ``shlex`` strips the command's quotes, the
#: script is an opaque blob that ``_path_like`` will happily read as one
#: nonsense path, so it has to be tokenised and zoned on its own.
INLINE_CODE_FLAGS: dict[str, frozenset[str]] = {
    "sh": frozenset({"-c"}),
    "bash": frozenset({"-c"}),
    "zsh": frozenset({"-c"}),
    "ksh": frozenset({"-c"}),
    "dash": frozenset({"-c"}),
    "python": frozenset({"-c"}),
    "python2": frozenset({"-c"}),
    "python3": frozenset({"-c"}),
    "node": frozenset({"-e", "-p", "--eval", "--print"}),
    "deno": frozenset({"-e", "--eval"}),
    "bun": frozenset({"-e", "--eval"}),
    "perl": frozenset({"-e", "-E"}),
    "ruby": frozenset({"-e"}),
    "php": frozenset({"-r"}),
    "lua": frozenset({"-e"}),
}

#: Interpreter *subcommands* whose following operand is inline code rather
#: than a file path. ``deno eval "..."`` runs its argument as code, and no
#: flag table will ever name it - ``deno -e`` is the flag spelling, already
#: covered above.
SUBCOMMAND_CODE: dict[str, frozenset[str]] = {
    "deno": frozenset({"eval"}),
}

#: Subcommand flags that swallow the next token, and plain subcommand flags,
#: for :data:`SUBCOMMAND_CODE`. ``deno eval --ext ts "code"`` must skip both
#: ``--ext`` and ``ts`` before reaching the code. A flag-shaped word is never
#: the code: returning it judges the flag and leaves the payload behind it
#: unzoned, so ``deno eval -A "cp a /etc/X"`` read as a bare ``-A`` and
#: reached ALLOW (R7). Every ``-``-prefixed word after the subcommand is
#: skipped - known plain flags, glued values (``--ext=ts``) and unknown flags
#: alike - and the first word that is not one is the code. If only flags
#: remain there is no code for the subcommand to run at all, so finding
#: nothing is the truth, not a guess.
SUBCOMMAND_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "deno": frozenset(
        {"--ext", "--config", "--import-map", "--lock", "--seed", "--location", "--v8-flags"}
    ),
}
SUBCOMMAND_FLAGS: dict[str, frozenset[str]] = {
    "deno": frozenset(
        {
            "-q",
            "--quiet",
            "--no-check",
            "--check",
            "--no-config",
            "--no-emit",
            "--no-remote",
            "--cached-only",
            "--no-lock",
            "--no-npm",
            "--vendor",
            "--reload",
        }
    ),
}

#: How many layers of inline script to walk into. ``bash -c 'bash -c ...'``
#: nests, but each layer's script is a substring of the last, so recursion
#: terminates on its own; the cap only bounds the damage from a pathological
#: input or a future parser change.
_MAX_INLINE_DEPTH = 4

#: Programs that execute a code file named as their first operand. ``source``
#: is ``bash builtin`` with the same effect as running the file.
SCRIPT_RUNNERS: frozenset[str] = INTERPRETERS | frozenset({"source"})

#: Shells whose ``-c`` script is shell code. It is re-tokenised and zoned
#: segment by segment, so a variable inside it is judged exactly like the same
#: word on the bare line: ``bash -c 'cp a $DEST'`` asks (as ``cp a $DEST``
#: does) while ``bash -c 'echo $HOME'`` is free (as ``echo $HOME`` is).
SHELL_INTERPRETERS: frozenset[str] = frozenset({"sh", "bash", "zsh", "ksh", "dash"})

#: awk-family programs whose first non-flag operand is *program text*, not a
#: path. ``awk 'BEGIN{print "x" > "/etc/X"}'`` writes files, runs commands
#: (``system()``, ``print ... | "cmd"``) and reads anything, yet ``awk`` sits
#: on :data:`READ_ONLY_COMMANDS` - a plain ``awk '{print $1}' f`` really is a
#: read - and it appears in no interpreter table, so its program text never
#: reached the zone check at all.
INLINE_PROGRAM_COMMANDS: frozenset[str] = frozenset({"awk", "gawk", "mawk", "nawk"})

#: awk flags whose value is a separate word (``-v var=val``, ``-F sep``), so
#: the word after them is not the program text.
_AWK_VALUE_FLAGS: frozenset[str] = frozenset({"-v", "-F", "-i"})

#: awk flags that read the program from a file instead of the command line:
#: there is no inline text to zone, and the following operand is data.
_AWK_FILE_FLAGS: frozenset[str] = frozenset({"-f", "--file"})

#: Wall-clock start of this process. A script created or changed after this
#: moment was authored during this run; the shell asks the owner before running
#: it. This is the write-then-run half of a prompt injection: fetched content
#: talks the model into writing a program, and the program then executes with
#: no approval of its own.
SESSION_START = time.time()

#: Commands past this size are not analysed. Every layer below — the regex
#: tables, the tokeniser, the per-segment zoning walks — runs over the text,
#: and a command of half a megabyte turns classification itself into a
#: denial-of-service against the bot's event loop. The command is not
#: truncated and judged on a prefix it did not run: a size the policy cannot
#: afford to read is one the owner approves by hand.
COMMAND_LENGTH_CAP = 200_000

#: Programs that take a free-text message, where a path in the text is prose and
#: not a target. ``git commit -m "drop the /etc fallback"`` writes to .git and
#: nowhere else, and treating the message as a path made such commits
#: uncommittable.
MESSAGE_COMMANDS: frozenset[str] = frozenset({"git", "hg", "svn"})

#: Flags whose argument is a message rather than a path.
MESSAGE_FLAGS: frozenset[str] = frozenset({"-m", "--message", "-F", "--file"})

#: Programs whose bare, non-flag operands are filesystem paths. This matters
#: because the most dangerous command in the policy is also the shortest:
#: ``rm -rf data`` has no ``/`` in it, so a path-shapedness test sees no path at
#: all and the write zone never gets a say. Restricting the list keeps programs
#: whose arguments are not paths — ``kill 1234`` takes a pid — from growing
#: invented write targets.
PATH_OPERAND_COMMANDS: frozenset[str] = frozenset(
    {
        "rm",
        "rmdir",
        "mkdir",
        "touch",
        "cp",
        "mv",
        "ln",
        "install",
        "rsync",
        "gcp",
        "ditto",
        "shred",
        "truncate",
        "tee",
        "chmod",
        "chown",
        "chgrp",
        "chattr",
        "tar",
        "unzip",
        "zip",
        "find",
        "fd",
        "grep",
        "rg",
        "ag",
        "sed",
        "awk",
        "sort",
        "uniq",
        "cut",
        "diff",
        "patch",
        "python",
        "python2",
        "python3",
        "node",
        "deno",
        "bun",
        "perl",
        "ruby",
        "php",
        "echo",
        "printf",
        "cat",
        "dd",
        "stat",
        "file",
        "wc",
        "readlink",
        "realpath",
        "tree",
    }
)

_OPERATORS = {";", "&&", "||", "|", "&", "(", ")", "{", "}", ">", ">>", "<<<", "<"}
_REDIRECTS = {">", ">>"}
_SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", "{", "}", "\n"}


# --------------------------------------------------------------------------- #
# Tokenising
# --------------------------------------------------------------------------- #


#: Multi-character operators the split below must not take apart: shlex hands
#: them over as one token and the separator and redirect tables match them as
#: units.
_MULTI_CHAR_OPERATORS: frozenset[str] = frozenset({">>", "&&", "||"})

#: The punctuation characters shlex groups runs of. A run like ``);`` is not in
#: :data:`_SEPARATORS`, so it travelled into segment operands as one nonsense
#: word - and for a destination-last command it displaced the real destination
#: from the zoning (``python3 -c 'os.system("cp a /etc/X");'`` wrote /etc/X
#: while the policy saw a write to a junk path named ``);``).
_PUNCT_CHARS: frozenset[str] = frozenset("()<>|&;")


def tokenize(command: str) -> list[str]:
    """Split a command line into words and shell operators, as one flat list.

    ``shlex`` with ``punctuation_chars`` handles quotes the way a shell does and
    returns ``|``, ``;``, ``>`` as separate tokens, which is what the structural
    checks need. Unparseable input (unbalanced quotes) falls back to whitespace
    splitting, and the caller still gets the regex verdicts.
    """
    # With no quoting, escaping, comments or shell punctuation, shlex's
    # whitespace split is exactly `str.split`. Skipping the lexer keeps a long
    # but ordinary command (thousands of `find -exec` words) from spending most
    # of classify in shlex, without changing a character of the result.
    if not any(char in command for char in "'\"\\#()<>|&;"):
        return command.split()
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return command.split()
    out: list[str] = []
    for token in tokens:
        if (
            len(token) > 1
            and token not in _MULTI_CHAR_OPERATORS
            and all(char in _PUNCT_CHARS for char in token)
        ):
            out.extend(token)
        else:
            out.append(token)
    return out


#: A heredoc introducer: ``<<`` with an optional ``-`` and an identifier or
#: quoted delimiter. ``<<<`` (here-string) is handled before this ever matches,
#: and a delimiter that is not an identifier (``$((x << 2))`` arithmetic, a
#: variable ``<<$EOF``) stays in the line untouched - its "body" then shows up
#: as commands, which errs strict, never loose.
_HEREDOC_START = re.compile(r"<<(-?)[ \t]*(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z_][A-Za-z0-9_]*))")


class _Heredoc(NamedTuple):
    """One heredoc lifted out of a multi-line command."""

    delimiter: str
    body: str
    terminated: bool


def _normalize_multiline(command: str) -> tuple[str, list[_Heredoc]]:
    """Fold a multi-line command into one line, extracting heredoc bodies.

    ``shlex`` treats a newline as whitespace, so :func:`tokenize` reads
    ``echo hi\nrm -rf ~/x`` as a single ``echo`` with three operands - while the
    shell runs two commands, and the second one sailed through the policy as an
    operand of the first. Every unquoted newline therefore becomes ``;`` here,
    which is what bash does to it, so ``_segments`` and every check downstream
    judges each line on its own. A newline that only continues the previous one
    (after ``|``, ``&&``, ``||`` or an escaped line break) becomes a space
    instead, so a command piped onto the next line is still seen as piped-on.

    Quoted spans, including ones that span lines, pass through untouched, and an
    unquoted ``#`` at a word start is dropped up to and including its newline:
    stopping short of the newline would leave a ``;`` that turns the comment
    into an empty command, which is harmless, but ``;``-joining with the comment
    left in place would let shlex's commenter swallow the line that follows.

    Heredoc bodies are data the shell never parses as commands, so they are
    lifted out and returned separately; the ``<<`` introducer and its delimiter
    stay in the line, so the token stream still shows which command feeds on
    the body. Quotes left unbalanced at the end of input leave the command
    untouched, matching the fallback :func:`tokenize` already has.
    """
    # Without a newline, a heredoc or a comment, every branch below emits the
    # characters it reads unchanged: line folding, continuation, comment
    # stripping and heredoc bodies all need one of those three. A 200k
    # single-line command therefore skips a character-by-character walk.
    if "\n" not in command and "#" not in command and "<<" not in command:
        return command, []
    out: list[str] = []
    heredocs: list[_Heredoc] = []
    # Delimiters introduced but not yet fed their body: ``cat <<A <<B`` opens
    # two on one line, and bash serves the bodies out in order.
    pending: list[tuple[str, bool]] = []
    in_single = in_double = in_backtick = False
    index = 0
    length = len(command)
    # The last few characters of the folded output, trailing whitespace
    # stripped, kept in lockstep with `out` by `emit`. Re-joining the whole
    # output for every newline made a newline-dense command quadratic; only
    # what the endswith check below can see — a final `|`, `&&` or `||` — has
    # to survive, and trailing whitespace never changes what the text ends
    # with, so whitespace emits leave `tail` alone.
    tail = ""

    def emit(text: str) -> None:
        nonlocal tail
        out.append(text)
        if text.strip():
            tail = (tail + text)[-8:]

    def continuation() -> bool:
        return tail.endswith(("|", "&&", "||"))

    def collect_body(delimiter: str, dash: bool, start: int) -> tuple[str, bool, int]:
        """The body lines up to the terminator, and whether it was found."""
        lines: list[str] = []
        index = start
        while index <= length:
            end = command.find("\n", index)
            line = command[index:] if end == -1 else command[index:end]
            if line == delimiter or (dash and line.lstrip("\t") == delimiter):
                next_index = length + 1 if end == -1 else end + 1
                return "\n".join(lines), True, next_index
            lines.append(line)
            if end == -1:
                break
            index = end + 1
        return "\n".join(lines), False, length + 1

    while index < length:
        char = command[index]
        if in_single:
            emit(char)
            if char == "'":
                in_single = False
            index += 1
            continue
        if in_double:
            if char == "\\" and index + 1 < length:
                if command[index + 1] == "\n":
                    index += 2  # escaped newline: a line continuation
                    continue
                emit(char)
                emit(command[index + 1])
                index += 2
                continue
            emit(char)
            if char == '"':
                in_double = False
            index += 1
            continue
        if in_backtick:
            emit(char)
            if char == "`":
                in_backtick = False
            index += 1
            continue

        # Unquoted.
        if char == "'":
            in_single = True
            emit(char)
            index += 1
            continue
        if char == '"':
            in_double = True
            emit(char)
            index += 1
            continue
        if char == "`":
            in_backtick = True
            emit(char)
            index += 1
            continue
        if char == "\\":
            if index + 1 < length:
                if command[index + 1] == "\n":
                    index += 2  # escaped newline: bash joins the lines as-is
                    continue
                emit(char)
                emit(command[index + 1])
                index += 2
                continue
            emit(char)
            index += 1
            continue
        if char == "\n":
            if pending:
                # The body starts on the line after the introducer; serve the
                # pending heredocs their bodies in the order bash would. The
                # newline after the terminator is a separator again, and it
                # belongs to this line, not to the body.
                index += 1
                while pending:
                    delimiter, dash = pending.pop(0)
                    body, terminated, index = collect_body(delimiter, dash, index)
                    heredocs.append(_Heredoc(delimiter, body, terminated))
                emit(";")
                continue
            emit(" " if continuation() else ";")
            index += 1
            continue
        if char == "#" and (not out or out[-1] in " \t;&|("):
            end = command.find("\n", index)
            index = length if end == -1 else end + 1
            continue  # the comment owns its newline too
        if char == "<" and command.startswith("<<<", index):
            emit("<<<")
            index += 3
            continue
        if char == "<":
            match = _HEREDOC_START.match(command, index)
            if match is not None:
                emit(match.group(0))
                delimiter = next(group for group in match.groups()[1:] if group is not None)
                pending.append((delimiter, match.group(1) == "-"))
                index = match.end()
                continue
            emit(char)
            index += 1
            continue
        emit(char)
        index += 1

    if pending:
        for delimiter, _dash in pending:
            heredocs.append(_Heredoc(delimiter, "", False))
    if in_single or in_double or in_backtick:
        # Unbalanced quotes: tokenize will fall back to whitespace splitting
        # anyway, so hand it the command as it arrived.
        return command, []
    return "".join(out), heredocs


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        c, r = candidate.resolve(), root.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        return False
    return c == r or r in c.parents


def _program_name(tokens: list[str]) -> str:
    """Name of the command being run, skipping any leading VAR=value assignments."""
    for token in tokens:
        if token in _SEPARATORS:
            return ""  # a leading separator: not something we can reason about
        if "=" in token and not token.startswith(("-", "/", "./", "../")):
            continue  # environment assignment
        return Path(token).name
    return ""


def _path_like(word: str) -> str | None:
    """Return the path portion of *word*, or None if it does not look like one."""
    if "=" in word:
        _, _, tail = word.partition("=")
        if tail.startswith(("/", "~", "./", "../")):
            return tail
        return None
    if word.startswith(("/", "~", "./", "../")) or word in {".", ".."}:
        return word
    if "/" in word and not word.startswith("-") and not word.endswith(":"):
        return word
    return None


def _absolute(raw: str, cwd: Path, home: Path | None) -> Path:
    """Turn one path-looking word into an absolute, lexically normalised path."""
    if raw.startswith("~"):
        base = home if home is not None else Path.home()
        return base if raw == "~" else Path(os.path.normpath(base / raw.lstrip("~/")))
    expanded = Path(raw).expanduser()
    if not expanded.is_absolute():
        expanded = cwd / expanded
    return Path(os.path.normpath(expanded))


def referenced_paths(tokens: list[str], cwd: Path, home: Path | None) -> list[Path]:
    """Best-effort extraction of path-looking arguments.

    Handles bare paths, ``--flag=/path`` and bare ``a/b`` forms. Not exhaustive
    by design; it feeds the write-zone check, which is one of several layers.
    """
    found: list[Path] = []
    for word in tokens:
        if word in _SEPARATORS:
            continue
        # _path_like pulls the value out of --flag=/path, so ask it first and let
        # it reject plain flags rather than skipping every dash-word here.
        raw = _path_like(word)
        if raw is None:
            continue
        found.append(_absolute(raw, cwd, home))
    return found


#: Quoted spans, single, double or backtick, including ones that span lines -
#: a multi-line ``python3 -c "..."`` script is exactly where a hidden path
#: lives. ``shlex`` throws the quotes away, so this has to go back to the raw
#: command to see them.
_QUOTED_SPAN = re.compile(r"'([^']*)'|\"([^\"]*)\"|`([^`]*)`")


def quoted_paths(command: str, cwd: Path, home: Path | None) -> list[Path]:
    """Paths that only appear *inside* a quoted string, for an interpreter.

    ``python3 -c "open('/home/momoi/.bashrc', 'a')"`` has no path token at all:
    the whole program is one argument, and a token walk sees a single opaque
    blob. Reading the quoted spans back out means the zoning check judges the
    literal the same way whether it was typed bare or passed to an interpreter.

    The scan is deliberately narrow, because this is the one heuristic that can
    invent a path out of ordinary prose:

    * only for :data:`INTERPRETERS`, where a string in an argument really is
      something the program opens — ``git commit -m "touch /etc/x"`` is a commit
      message, not a write;
    * only spans with no whitespace, because ``open("a b")`` is a filename with
      a space in it, not two paths.

    Nesting is handled by re-scanning rather than by matching to a fixed depth:
    a span that is not itself a path gets scanned again, so the path inside
    ``"open('/etc/x','w')"`` is found whether or not the wrapper around it
    happens to contain whitespace. ``seen_spans`` is what stops a span that
    quotes itself from looping.
    """
    found: list[Path] = []
    pending = [command]
    seen_spans: set[str] = set()
    while pending:
        text = pending.pop()
        for match in _QUOTED_SPAN.finditer(text):
            span = next(group for group in match.groups() if group is not None).strip()
            if not span or span in seen_spans:
                continue
            seen_spans.add(span)
            raw = _path_like(span)
            looks_like_path = raw is not None and (
                raw.startswith(("/", "~", "./", "../")) or span in {".", ".."}
            )
            if looks_like_path and not any(char.isspace() for char in span):
                found.append(_absolute(raw, cwd, home))
                continue
            # Prose, or a wrapper around a quoted path: look one level in.
            pending.append(span)
    return found


def operand_paths(tokens: list[str], program: str, cwd: Path, home: Path | None) -> list[Path]:
    """Bare, non-flag operands of a path-taking program, resolved to absolute paths.

    ``rm -rf data`` and ``mkdir build`` name their targets without a separator in
    them, so :func:`_path_like` returns None and the write zone is never asked.
    The program gate is what keeps this honest: ``kill 1234`` and ``git commit
    -m wip`` take arguments that are not paths, and resolving those would
    manufacture write targets out of pids and words.
    """
    if program not in PATH_OPERAND_COMMANDS:
        return []
    found: list[Path] = []
    for word in _operands(tokens):
        if word.isdigit():  # a pid, a mode, a count: not a path
            continue
        found.append(_absolute(word, cwd, home))
    return found


def _message_paths(tokens: list[str], base: Path, home: Path | None) -> set[Path]:
    """Paths that appear inside a commit message, and so are not write targets.

    A message is the one argument that routinely *mentions* a path without
    touching it. Reading ``git commit -m 'remove the /etc fallback'`` as a write
    to /etc denies a commit that only edits a file in the workspace.
    """
    paths: set[Path] = set()
    for index, token in enumerate(tokens):
        if token not in MESSAGE_FLAGS:
            continue
        for word in tokens[index + 1 :]:
            if word in _SEPARATORS or word.startswith("-"):
                break
            raw = _path_like(word)
            if raw is not None:
                paths.add(_absolute(raw, base, home))
            break  # the message is a single argument
    return paths


def _operands(tokens: list[str]) -> list[str]:
    """The tokens after the program name, minus flags.

    The program name itself has to come off: in ``cd /etc && rm -rf passwd``
    the segment is ``rm -rf passwd`` and the *word* ``rm`` is the command, not a
    file in /etc. Leading ``VAR=value`` assignments come off for the same reason
    ``_program_name`` skips them.
    """
    words: list[str] = []
    seen_program = False
    for token in tokens:
        if token in _SEPARATORS:
            break
        if not seen_program:
            if "=" in token and not token.startswith(("-", "/", "./", "../")):
                continue  # environment assignment
            seen_program = True
            continue
        if token.startswith("-"):
            continue
        words.append(token)
    return words


#: The letters a short flag is made of. Stripping a run of them off a glued
#: value is how getopt reads ``-Tuploads/x``: one flag char, then the value.
_FLAG_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _flag_borne_words(tokens: list[str]) -> list[str]:
    """The words a flag token *carries*, for the read guard and nothing else.

    A path can sit inside the flag itself: ``grep -fuploads/42/notes.md p .``
    reads the file named straight after the flag char and ``dd
    if=uploads/42/notes.md of=x`` names it as ``if=``. :func:`_operands` drops
    every dash-word to get at the operands, and :func:`_path_like` lifts a value
    out of ``flag=path`` only when that value starts at the root - so a
    *relative* path glued to a flag reached neither the read-only pass nor the
    sources of a mutating command, and the read guard (the only layer that
    knows about another chat's uploads, a credential or protected per-chat
    state) never saw it (R5/R6). A spaced ``-f uploads/42/notes.md`` was always
    refused; this is that same command with no space in it.

    Only :func:`_read_deny` is fed from here, which is what keeps this loose:
    a word that is really a flag (``-rn`` -> ``rn``, ``--color=auto`` ->
    ``auto``) resolves to a path that is not there and costs one existence
    check, while a word that names a credential or another chat's file stops
    the command. Write zoning deliberately does not use this - inventing a
    write target out of a flag would ask about files nobody named.
    """
    words: list[str] = []

    def offer(value: str) -> None:
        value = value.strip()
        if not value:
            return
        candidates = [value]
        # `-f.env`, `-Tuploads/x`, `-qvTuploads/x`: the name only reads as a
        # path once the flag char(s) in front of it are gone. Only worth
        # peeling when the word already looks like a path, so a plain `-rn`
        # does not turn into a walk over two junk names.
        if "/" in value or "." in value:
            letters = len(value) - len(value.lstrip(_FLAG_CHARS))
            candidates += [value[index:] for index in range(1, letters + 1)]
        for candidate in candidates:
            if candidate and candidate not in words:
                words.append(candidate)

    for token in tokens:
        if token in _SEPARATORS:
            continue
        if token.startswith("-"):
            head, equals, value = token.lstrip("-").partition("=")
            offer(value if equals else head)
        elif "=" in token:
            offer(token.partition("=")[2])
    return words


def _recursive_upload_scan(
    tokens: list[str], program: str, base: Path, project_root: Path, chat_id: int | str | None
) -> bool:
    """Whether a chat command can recursively discover other chats' uploads."""
    if chat_id is None or program not in {"grep", "rg"}:
        return False
    if not any(
        token == "--recursive"
        or (token.startswith("-") and not token.startswith("--") and "r" in token)
        for token in tokens
    ):
        return False
    operands = _operands(tokens)
    if len(operands) < 2:
        return False
    uploads = (project_root / "workspace" / "uploads").resolve()
    for raw in operands[1:]:
        candidate = _absolute(raw, base, None)
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_dir():
            continue
        if resolved == uploads or resolved in uploads.parents or uploads in resolved.parents:
            return True
    return False


def _segments(tokens: list[str]) -> list[list[str]]:
    """Split a token list on shell operators so each command is judged alone."""
    out: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in _SEPARATORS:
            if current:
                out.append(current)
            current = []
        else:
            current.append(token)
    if current:
        out.append(current)
    return out


#: Commands that move the shell's working directory mid-line.
_CD_COMMANDS: frozenset[str] = frozenset({"cd", "pushd", "popd"})


def effective_cwd(tokens: list[str], cwd: Path, home: Path | None) -> Path | None:
    """The directory the command really runs in, or None if that is unknowable.

    A shell starts in *cwd* and ``cd`` moves it for the rest of the line, so
    ``cd .. && rm -rf data`` deletes a sibling of the workspace. Resolving that
    ``data`` against the workspace would wave it through, which is why this is
    worth resolving properly rather than banning the ``..`` token: the token is
    not the problem, the unfollowed ``cd`` is.

    Returns None for ``cd -``, ``cd $DIR`` and anything else that depends on
    state the policy cannot see. Guessing a base there would silently weaken
    every check that runs afterwards, so the caller escalates instead.
    """
    base = cwd
    for segment in _segments(tokens):
        program = _program_name(segment)
        if program in _CD_COMMANDS:
            if program == "popd":
                return None
            target = next((word for word in segment[1:] if not word.startswith("-")), None)
            if target is None or target == "-":
                return None  # bare `cd` and `cd -` both depend on shell state
            if "$" in target or "`" in target:
                return None
            base = _absolute(target, base, home)
        elif program == "env":
            # `-C /etc`, `-C/etc`, `--chdir /etc` and `--chdir=/etc` all move
            # the same directory. Only the two spaced spellings were followed,
            # so a glued one ran its command in /etc while every operand was
            # still judged against the workspace (R13).
            target: str | None = None
            found = False
            for position in range(1, len(segment)):
                word = segment[position]
                if word in {"-C", "--chdir"}:
                    found = True
                    if position + 1 < len(segment):
                        target = segment[position + 1]
                    break
                if word.startswith("--chdir="):
                    found = True
                    target = word.split("=", 1)[1]
                    break
                if word.startswith("-C") and len(word) > 2:
                    found = True
                    target = word[2:]
                    break
            if found:
                if target is None:
                    return None  # the flag is there but its value is not
                base = _absolute(target, base, home)
    return base


def _unwrap_chain(tokens: list[str]) -> list[str]:
    """Every program name *tokens* can run, outermost wrapper first.

    The first element is the program as written, each following element is the
    next wrapper peeled off, and the last is what actually runs. ``timeout 5
    env cp a b`` reads ``["timeout", "env", "cp"]``. Peeling has to be a
    fixpoint, not one step: a single peel leaves ``env`` - which is on
    :data:`READ_ONLY_COMMANDS` - as the judged program, and the read-only
    branch then skips every write-zone, protected-file and protected-state
    check for the command hiding behind it.
    """
    chain: list[str] = []
    rest = list(tokens)
    while rest:
        program = _program_name(rest)
        if not program:
            break  # leading separator or nothing at all
        chain.append(program)
        if program not in DELEGATING_COMMANDS:
            break
        index = _interpreter_index(rest)
        if index is None or index >= len(rest):
            break  # wrapper with nothing to hand its arguments to
        rest = rest[index:]
    return chain


def _unwrap_program(tokens: list[str]) -> str:
    """The program that will actually run, looking through thin wrappers.

    ``env cp a /etc/passwd`` is a write to a system path wearing a read-only
    program's name. ``env`` is on the read-only list because ``env`` on its own
    really does only print the environment, so the wrappers have to be peeled
    off - all of them - before the zone check means anything.
    """
    chain = _unwrap_chain(tokens)
    return chain[-1] if chain else _program_name(tokens)


def _program_token(tokens: list[str]) -> str | None:
    """The program word as typed, skipping leading ``VAR=value`` assignments."""
    for token in tokens:
        if token in _SEPARATORS:
            return None
        if "=" in token and not token.startswith(("-", "/", "./", "../")):
            continue
        return token
    return None


def _interpreter_index(tokens: list[str]) -> int | None:
    """Index of the program that will actually run, looking through wrappers."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _SEPARATORS:
            return None
        if "=" in token and not token.startswith(("-", "/", "./", "../")):
            index += 1
            continue
        if Path(token).name in DELEGATING_COMMANDS:
            name = Path(token).name
            value_flags = _DELEGATOR_VALUE_FLAGS.get(name, frozenset())
            index += 1
            # Some wrappers name a positional operand *before* the command:
            # flock's lock file always, taskset's CPU mask and setarch's
            # architecture when they are not given as flags. A mask or arch
            # name carries a digit (`0x1`, `x86_64`), which is what tells it
            # apart from the program that follows.
            positional = name == "flock"
            digit_positional = name in {"taskset", "setarch"}
            while index < len(tokens):
                word = tokens[index]
                if word in _SEPARATORS:
                    return None
                if word in value_flags:
                    index += 2  # the flag and the value it swallows
                    continue
                if not word.startswith("-"):
                    if positional:
                        positional = False
                        index += 1
                        continue
                    if digit_positional and any(char.isdigit() for char in word):
                        digit_positional = False
                        index += 1
                        continue
                if (
                    word.startswith("-")
                    or word.isdigit()
                    or ("=" in word and not word.startswith(("/", "~", "./", "../")))
                ):
                    index += 1
                    continue
                break
            continue
        return index
    return None


def _script_tokens(text: str) -> list[str]:
    """Tokens of an inline script, with quoted spans flattened first.

    ``shlex`` keeps a quoted span whole, so ``os.system('rm -rf /etc/X')``
    arrives from :func:`tokenize` with the span as one token and the zoning
    would see the same opaque blob the ``-c`` argument was. Peeling the quotes
    first turns the span back into the words it holds - conservative for
    zoning, which wants to see every path-shaped word, and harmless for prose,
    which zones to nothing either way.
    """
    flattened = text
    for _ in range(8):
        stripped = _QUOTED_SPAN.sub(
            lambda match: next(group for group in match.groups() if group is not None) or "",
            flattened,
        )
        if stripped == flattened:
            break
        flattened = stripped
    return tokenize(flattened)


def _script_starts_with_variable(text: str) -> bool:
    """Whether an inline script's program word is a variable expansion.

    ``bash -c "$X"`` and ``bash -c 'FOO=1 $CMD'`` run whatever the variable
    holds, so the whole script stays an unknowable target. ``bash -c 'echo
    $HOME'`` starts with a real command and is judged by the commands inside
    the script (which is how the bare ``echo $HOME`` is judged).
    """
    for token in _script_tokens(text):
        if token in _SEPARATORS:
            break
        if "=" in token and not token.startswith(("-", "/", "./", "../")):
            continue  # leading VAR=value assignment, not the program
        return "$" in token or "`" in token
    return False


def _inline_script_value(tokens: list[str]) -> tuple[int, str] | None:
    """Index and text of an interpreter's inline-code argument, if there is one.

    ``bash -c 'rm -rf /etc/X'`` reaches this function with the quotes already
    stripped by :func:`tokenize`, so the whole script sits in one token that the
    path zoning would otherwise judge as a single nonsense project path. The
    caller re-tokenises this value and zones the commands inside it.

    Combined short flags are read the way bash reads them: ``bash -cx
    'code'`` runs the code even though ``c`` does not end the cluster (``x``
    becomes -x, and the next word is still the script), so any position of a
    flag char inside a short cluster counts.
    """
    index = _interpreter_index(tokens)
    if index is None:
        return None
    program = Path(tokens[index]).name
    code_flags = INLINE_CODE_FLAGS.get(program)
    code_subcommands = SUBCOMMAND_CODE.get(program, frozenset())
    if not code_flags and not code_subcommands:
        return None
    code_flags = code_flags or frozenset()
    flag_chars = {flag[1] for flag in code_flags if len(flag) == 2}
    other_value_chars = {
        flag[1] for flag in INTERPRETER_VALUE_FLAGS.get(program, frozenset()) if len(flag) == 2
    } - flag_chars
    for position in range(index + 1, len(tokens)):
        token = tokens[position]
        if token in _SEPARATORS:
            return None
        if token in code_subcommands:
            # `deno eval "code"`: the code is the first word after the
            # subcommand that is neither one of its flags nor a flag's value.
            sub_value_flags = SUBCOMMAND_VALUE_FLAGS.get(program, frozenset())
            sub_flags = SUBCOMMAND_FLAGS.get(program, frozenset())
            inner_position = position + 1
            while inner_position < len(tokens):
                word = tokens[inner_position]
                if word in _SEPARATORS:
                    return None
                if word in sub_value_flags:
                    inner_position += 2
                    continue
                if word in sub_flags or (word.startswith("-") and len(word) > 1):
                    inner_position += 1
                    continue
                return inner_position, word
            return None
        if token in code_flags:
            if position + 1 < len(tokens) and tokens[position + 1] not in _SEPARATORS:
                return position + 1, tokens[position + 1]
            return None
        for flag in code_flags:
            if flag.startswith("--") and token.startswith(flag + "="):
                return position, token.split("=", 1)[1]
            # Quotes glued to a long flag without ``=``: `node --eval'cp a
            # /etc/X'` reaches here as one token. Judging the tail covers the
            # runtimes that accept the glue and costs the ones that error out
            # on it a stricter verdict than they earn.
            if flag.startswith("--") and token.startswith(flag) and len(token) > len(flag):
                return position, token[len(flag) :]
        if len(token) > 2 and token.startswith("-") and not token.startswith("--"):
            # A short cluster, read the way getopt reads it, left to right: the
            # first value-taking flag char ends the cluster (the rest of the
            # word is its value), and the first code-flag char marks where the
            # value starts. Glued onto the flag - `bash -c'cp NOTES.md
            # /etc/X'`, `python3 -c'open("/etc/X","w")'` - the whole script
            # hides in this one token, which both the flag match above and the
            # path zoning below judge as a single nonsense path. The remainder
            # after the flag char *is* the value: getopt runtimes (env, python,
            # node) run it exactly so, and a shell that rejects the glued word
            # as an unknown option gets a stricter verdict than it earns.
            # A remainder of bare letters and digits stays ambiguous - `bash
            # -cx` is a cluster whose code is the next word - so the value is
            # looked up in the next token, as for the spaced form.
            glued: str | None = None
            for char_index, char in enumerate(token[1:], start=1):
                if char in flag_chars:
                    glued = token[char_index + 1 :]
                    break
                if char in other_value_chars:
                    break  # the rest of the cluster is that flag's value
            if glued is not None:
                if glued and not glued.isalnum():
                    return position, glued
                if position + 1 < len(tokens) and tokens[position + 1] not in _SEPARATORS:
                    return position + 1, tokens[position + 1]
                return None
    return None


def _wrapper_script_value(tokens: list[str]) -> tuple[int, str] | None:
    """Index and text of a wrapper argument that is really a shell script.

    ``env -S "cp a /etc/X"`` splits its argument on whitespace and runs the
    result as a command line, ``flock -c "cmd"`` hands it to ``sh -c``,
    ``watch`` joins its remaining arguments into one string and runs that the
    same way, on repeat, and ``parallel`` runs its command template through a
    shell for every job. In all four the string is code - the same payload as
    a ``-c`` value. Judged as one token it was a nonsense path, and the write
    it carries never reached the zone check. These are wrappers, so the search
    walks the same chain :func:`_interpreter_index` walks: ``timeout 5 env -S
    "..."`` has to find it too, or the payload behind the outer wrapper is
    judged as nothing at all.
    """
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _SEPARATORS:
            return None
        if "=" in token and not token.startswith(("-", "/", "./", "../")):
            index += 1
            continue
        name = Path(token).name
        if name == "env":
            position = index + 1
            while position < len(tokens):
                word = tokens[position]
                if word in _SEPARATORS:
                    return None
                if word in {"-S", "--split-string"}:
                    if position + 1 < len(tokens) and tokens[position + 1] not in _SEPARATORS:
                        return position + 1, tokens[position + 1]
                    return None
                if word.startswith("--split-string="):
                    return position, word.split("=", 1)[1]
                if word.startswith("--split-string") and len(word) > len("--split-string"):
                    # Glued without ``=``: `env --split-string'cp a /etc/X'`
                    # reaches here as one token, and the tail is the split
                    # string either way it is run.
                    return position, word[len("--split-string") :]
                if "=" in word and not word.startswith(("-", "/", "./", "../")):
                    position += 1  # VAR=value passed through to the command
                    continue
                if word in _DELEGATOR_VALUE_FLAGS.get("env", frozenset()):
                    position += 2
                    continue
                if word.startswith("-") and len(word) > 1:
                    # A short cluster, read the way env's getopt reads it, left
                    # to right: the first ``S`` starts the split string glued to
                    # the flag (`env -S'cp a /etc/X'` hides the payload in this
                    # one token), and the first value-taking flag char ends the
                    # cluster with its value in the rest of the word.
                    for char_index, char in enumerate(word[1:], start=1):
                        if char == "S":
                            glued = word[char_index + 1 :]
                            if glued:
                                return position, glued
                            if (
                                position + 1 < len(tokens)
                                and tokens[position + 1] not in _SEPARATORS
                            ):
                                return position + 1, tokens[position + 1]
                            return None
                        if char in {"u", "C"}:
                            break  # the rest of the cluster is that flag's value
                    position += 1
                    continue
                break  # env's program: keep walking the chain from there
            if position >= len(tokens):
                return None  # env with only flags: nothing left to run
            index = position
            continue
        if name == "flock":
            position = index + 1
            while position < len(tokens):
                word = tokens[position]
                if word in _SEPARATORS:
                    return None
                if word in {"-c", "--command"}:
                    if position + 1 < len(tokens) and tokens[position + 1] not in _SEPARATORS:
                        return position + 1, tokens[position + 1]
                    return None
                if word.startswith("--command="):
                    return position, word.split("=", 1)[1]
                if word.startswith("--command") and len(word) > len("--command"):
                    return position, word[len("--command") :]
                if word in _DELEGATOR_VALUE_FLAGS.get("flock", frozenset()):
                    position += 2
                    continue
                if word.startswith("-") and len(word) > 1 and not word.startswith("--"):
                    # A short cluster, read the way getopt reads it: the first
                    # ``c`` starts the shell command glued to the flag
                    # (`flock -c'cp a /etc/X'`), and the first value-taking
                    # flag char ends the cluster with its value in the word.
                    for char_index, char in enumerate(word[1:], start=1):
                        if char == "c":
                            glued = word[char_index + 1 :]
                            if glued:
                                return position, glued
                            if (
                                position + 1 < len(tokens)
                                and tokens[position + 1] not in _SEPARATORS
                            ):
                                return position + 1, tokens[position + 1]
                            return None
                        if char in {"E", "w", "T"}:
                            break  # the rest of the cluster is that flag's value
                    position += 1
                    continue
                if word.startswith("-"):
                    position += 1  # a long flag
                    continue
                position += 1  # the lock file sits before -c, not after it
                continue
            return None
        if name == "watch":
            position = index + 1
            while position < len(tokens):
                word = tokens[position]
                if word in _SEPARATORS:
                    return None
                if word in _DELEGATOR_VALUE_FLAGS.get("watch", frozenset()):
                    position += 2
                    continue
                if word.startswith("-") and len(word) > 1:
                    position += 1
                    continue
                break
            if position >= len(tokens):
                return None
            # watch joins every remaining argument into one string and hands
            # it to sh -c, on repeat - so the whole tail is the code.
            end = position
            while end < len(tokens) and tokens[end] not in _SEPARATORS:
                end += 1
            return position, " ".join(tokens[position:end])
        if name == "parallel":
            # GNU parallel does not take a program and arguments: the first
            # non-flag word is a command *template* that parallel hands to a
            # shell itself. Judging it as a bare program word (or, with a
            # leading ``:::``, as the separator) left the template unzoned, so
            # `parallel ::: 'cp NOTES.md /etc/X'` and a skill write behind the
            # same spelling reached ALLOW (§7.3.1). Everything from the
            # template to the end of the segment is shell code, exactly like
            # watch's tail; a leading ``:::`` only separates input arguments.
            value_flags = _DELEGATOR_VALUE_FLAGS.get("parallel", frozenset())
            position = index + 1
            while position < len(tokens):
                word = tokens[position]
                if word in _SEPARATORS:
                    return None
                if word in value_flags:
                    position += 2
                    continue
                if word == ":::":
                    position += 1
                    continue
                if word.startswith("-") and len(word) > 1:
                    position += 1
                    continue
                break
            if position >= len(tokens):
                return None
            end = position
            while end < len(tokens) and tokens[end] not in _SEPARATORS:
                end += 1
            return position, " ".join(tokens[position:end])
        if name in DELEGATING_COMMANDS:
            index += 1
            value_flags = _DELEGATOR_VALUE_FLAGS.get(name, frozenset())
            while index < len(tokens):
                word = tokens[index]
                if word in value_flags:
                    index += 2
                    continue
                if (
                    word.startswith("-")
                    or word.isdigit()
                    or ("=" in word and not word.startswith(("/", "~", "./", "../")))
                ):
                    index += 1
                    continue
                break
            continue
        return None  # a plain program with no env before it
    return None


def _inline_program_value(tokens: list[str]) -> tuple[int, str] | None:
    """Index and text of an awk-family program operand, if there is one.

    ``awk 'BEGIN{...}'`` has no flag marking its code - the program is a bare
    operand - so :func:`_inline_script_value` never sees it and the read-only
    name lets the whole segment skip write zoning. The caller re-tokenises
    this value exactly like a ``-c`` script, so the commands inside the awk
    program get the same zoning as commands on the line itself.
    """
    index = _interpreter_index(tokens)
    if index is None:
        return None
    if Path(tokens[index]).name not in INLINE_PROGRAM_COMMANDS:
        return None
    position = index + 1
    while position < len(tokens):
        token = tokens[position]
        if token in _SEPARATORS:
            return None
        if token in _AWK_FILE_FLAGS:
            return None  # program comes from a file; the rest are data files
        if token in _AWK_VALUE_FLAGS:
            position += 2
            continue
        if token.startswith("-") and len(token) > 1:
            position += 1
            continue
        return position, token
    return None


def script_paths(tokens: list[str], cwd: Path, home: Path | None) -> list[Path]:
    """Files an interpreter (or ``source``) is asked to execute.

    Only the first non-flag operand is a script: operands after it are
    arguments the script reads, and flags such as ``-c``, ``-m`` and ``-e``
    carry inline code or a module name instead of a path.
    """
    index = _interpreter_index(tokens)
    if index is None:
        return []
    program = Path(tokens[index]).name
    if program in INLINE_PROGRAM_COMMANDS:
        # `awk -f prog.awk` runs the program stored in that file - the same
        # write-then-run as an interpreter script, and until now the one
        # execution path with no freshness gate at all (R12). Only the file
        # flags name a program: `-v` names a variable and `-F` a separator.
        file_flags = _AWK_FILE_FLAGS | {"-i", "--include"}
        word_index = index + 1
        while word_index < len(tokens):
            word = tokens[word_index]
            if word in _SEPARATORS:
                break
            if word in file_flags:
                if word_index + 1 < len(tokens) and tokens[word_index + 1] not in _SEPARATORS:
                    return [_absolute(tokens[word_index + 1], cwd, home)]
                break
            if word.split("=", 1)[0] in file_flags and "=" in word:
                return [_absolute(word.split("=", 1)[1], cwd, home)]
            if word.startswith("-") and len(word) > 2 and not word.startswith("--"):
                glued = next(
                    (
                        flag
                        for flag in file_flags
                        if not flag.startswith("--") and word.startswith(flag)
                    ),
                    None,
                )
                if glued:
                    return [_absolute(word[len(glued) :], cwd, home)]
                word_index += 1
                continue
            break  # the first bare operand is inline program text, not a file
        return []
    if program not in SCRIPT_RUNNERS:
        return []
    value_flags = INTERPRETER_VALUE_FLAGS.get(program, frozenset())
    word_index = index + 1
    while word_index < len(tokens):
        word = tokens[word_index]
        if word in _SEPARATORS:
            break
        if word == "<":
            # `python3 < fresh.py` feeds the file to the interpreter on stdin,
            # which executes it exactly like a named script, so the next
            # non-flag token is the executed script and the freshness gate has
            # to name it. (`<` deliberately stays out of `_REDIRECTS`: the
            # file is read, never written.)
            word_index += 1
            while word_index < len(tokens) and tokens[word_index].startswith("-"):
                word_index += 1
            if word_index < len(tokens) and tokens[word_index] not in _SEPARATORS:
                return [_absolute(tokens[word_index], cwd, home)]
            return []
        if word.startswith("-"):
            word_index += 2 if word in value_flags else 1
            continue
        return [_absolute(word, cwd, home)]
    return []


def _direct_script(tokens: list[str], cwd: Path, home: Path | None) -> Path | None:
    """The program itself when the command executes a path (``./build.sh``)."""
    raw = _program_token(tokens)
    if raw is None:
        return None
    path = _path_like(raw)
    return _absolute(path, cwd, home) if path is not None else None


#: Programs whose bare operands name files they create or replace. Only these
#: feed the same-command authoring check: an interpreter's operands are read,
#: not written, and counting them would call every script self-authored.
CREATING_COMMANDS: frozenset[str] = frozenset({"touch", "mkdir", "tee", "truncate", "shred"})


def _command_write_targets(tokens: list[str], base: Path, home: Path | None) -> set[Path]:
    """Paths this command line creates or writes before later segments run.

    ``echo ... > x.py && python3 x.py`` has no pre-existing file for the
    freshness check to see, so the redirect target itself counts as authored
    by the same command.
    """
    written: set[Path] = set()
    for word in _redirect_destinations(tokens):
        if word:
            written.add(_absolute(word, base, home))
    for segment in _segments(tokens):
        program = _unwrap_program(segment)
        targets = operand_paths(segment, program, base, home)
        if program in DESTINATION_LAST_COMMANDS:
            targets = targets[-1:]
        elif program in CREATING_COMMANDS:
            pass
        else:
            continue
        written.update(targets)
    return written


def _written_since(path: Path, session_start: float) -> bool:
    """True when *path* exists and was created or changed after *session_start*.

    ctime counts alongside mtime: ``utime`` backdates an mtime for free, but a
    metadata change updates ctime and userspace cannot set ctime at all — so a
    file planted with a forged "old" mtime still shows the write.
    """
    try:
        stat = path.stat()
    except OSError:
        return False
    return stat.st_mtime >= session_start or stat.st_ctime >= session_start


def _zone(path: Path, project_root: Path, home: Path | None) -> str:
    """Classify a path as ``system`` / ``home`` / ``outside`` / ``project``."""
    text = os.path.normpath(str(path))
    for prefix in SYSTEM_PREFIXES:
        normalised = os.path.normpath(prefix)
        if text == normalised or text.startswith(normalised + os.sep):
            return "system"
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    # Checked again after resolution so a symlink that points at /etc is caught
    # as the system path it really is, not as the innocent name it was given.
    resolved_text = os.path.normpath(str(resolved))
    if resolved_text != text:
        for prefix in SYSTEM_PREFIXES:
            normalised = os.path.normpath(prefix)
            if resolved_text == normalised or resolved_text.startswith(normalised + os.sep):
                return "system"
    if _is_within(resolved, project_root):
        return "project"
    if home is not None and _is_within(resolved, home):
        return "home"
    return "outside" if resolved.is_absolute() else "project"


def _has_protected_subpath(path: Path) -> str | None:
    """Name the first :data:`PROTECTED_SUBPATHS` entry contained in *path*, if any."""
    parts = path.parts
    for protected in PROTECTED_SUBPATHS:
        span = len(protected)
        for start in range(len(parts) - span + 1):
            if tuple(parts[start : start + span]) == protected:
                return "/".join(protected)
    return None


#: Sinks that destroy nothing, so writing to them is how you throw output
#: away. Without this the zone check would deny `2>/dev/null` as a write to
#: /dev, which is the single most common redirection there is.
DEV_SINKS: frozenset[str] = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})


def _is_dev_sink(path: Path) -> bool:
    """True for /dev/null and friends, by literal name or after resolution."""
    text = os.path.normpath(str(path))
    if text in DEV_SINKS or text.startswith("/dev/fd/"):
        return True
    try:
        text = os.path.normpath(str(path.resolve()))
    except OSError:  # pragma: no cover - broken symlink loop
        return False
    return text in DEV_SINKS or text.startswith("/dev/fd/")


def _exists(path: Path) -> bool:
    """Does *path* name something that is already there?

    Follows symlinks, and a broken symlink counts: writing through one lands
    on its target, which is exactly the content the overwrite check protects.
    An unstatable path counts too — when in doubt, ask.
    """
    try:
        return path.exists() or path.is_symlink()
    except OSError:  # pragma: no cover - unstatable path
        return True


def _redirect_destinations(tokens: list[str]) -> list[str]:
    """Every token sitting on the right of a ``>`` or ``>>``."""
    out: list[str] = []
    for index, token in enumerate(tokens):
        if token not in _REDIRECTS:
            continue
        if index > 0 and tokens[index - 1] == "-":
            continue  # `ls -> f` is an arrow, not a redirection
        out.append(tokens[index + 1] if index + 1 < len(tokens) else "")
    return out


#: Programs where a destination operand clobbers whatever is already at that
#: name. The check runs against the filesystem, not the command line:
#: ``mv a b`` is only an overwrite when ``b`` exists, and asking on every
#: move would train the owner to tap Confirm without reading.
OVERWRITE_COMMANDS: frozenset[str] = frozenset(
    {"cp", "mv", "ln", "install", "rsync", "gcp", "ditto", "tee"}
)

#: For these, an existing *directory* destination does not mean a clobber:
#: ``mv a existing-dir/`` writes ``existing-dir/a``, and only that name
#: decides. Anything else with an existing directory destination (rsync's
#: merge, ``install -d``) is judged conservatively and asked about.
SINGLE_SOURCE_DEST_COMMANDS: frozenset[str] = frozenset({"cp", "mv", "ln", "install"})


def _flag_values(tokens: list[str], flags: tuple[str, ...]) -> list[str]:
    """The values given to *flags*, in ``-f value``, ``-fvalue`` or ``--flag=value`` form."""
    values: list[str] = []
    for index, token in enumerate(tokens):
        for flag in flags:
            if token == flag and index + 1 < len(tokens):
                values.append(tokens[index + 1])
            elif flag.startswith("--") and token.startswith(flag + "="):
                values.append(token.split("=", 1)[1])
            elif len(flag) == 2 and token.startswith(flag) and len(token) > 2:
                values.append(token[2:])
    return values


def _ln_creates_symlink(tokens: list[str]) -> bool:
    """Whether this ``ln`` invocation makes a symlink.

    Short flags are often bundled (``ln -sf target link``), so the exact-token
    test the hard-link guard used missed them and refused a plain symlink as
    if it were a hard link to the protected target.
    """
    for token in tokens:
        if token == "--symbolic":
            return True
        # `-S` is --suffix and takes a value; only lowercase `s` means symbolic.
        if token.startswith("-") and not token.startswith("--") and "s" in token[1:]:
            return True
    return False


def _readonly_write_targets(tokens: list[str], base: Path, home: Path | None) -> list[Path]:
    """Files a *read-only* command still writes, under its output flags.

    ``sort``, ``sed``, ``tree``, ``uniq`` and ``xxd`` are in
    :data:`READ_ONLY_COMMANDS` because their common form prints to stdout; with
    ``-o``, ``-i``, a second operand or ``-r`` one of their operands becomes the
    output. Without this, ``sort -o ../config.toml ../config.toml`` was an
    ``allow`` and the state-file guard never saw the write.
    """
    program = _unwrap_program(tokens)
    operands = _operands(tokens)
    # These operands are filenames by definition, including bare names that
    # `_path_like` ignores (`sort -o out.txt ...`). Flag values that are numbers
    # (`uniq -f 2`, `xxd -c 16`) are dropped so they are not mistaken for input.
    words = [word for word in operands if not word.isdigit()]

    def paths(items: list[str]) -> list[Path]:
        return [_absolute(word, base, home) for word in items]

    if program == "sed":
        in_place = any(
            token == "--in-place"
            or token.startswith("--in-place=")
            or (token.startswith("-i") and not token.startswith("--"))
            for token in tokens
        )
        return paths(words) if in_place else []
    if program == "sort":
        return paths(_flag_values(tokens, ("-o", "--output")))
    if program == "tree":
        return paths(_flag_values(tokens, ("-o",)))
    if program == "xxd":
        # `xxd -r [input [output]]`: the last file operand is the write target.
        return paths(words[-1:]) if "-r" in tokens and len(words) > 1 else []
    if program == "uniq":
        # `uniq [input [output]]`: with two files, the last one is the output.
        return paths(words[-1:]) if len(words) > 1 else []
    return []


def _protected_project_path(path: Path, project_root: Path | None) -> str | None:
    """The project-state file a write to *path* would land on, if any.

    Matched after resolution and relative to *project_root*, so a symlink into
    the file is caught the same way the literal name is, and a nested
    ``config.toml`` in some other project is not.

    Matched as a prefix, so an entry can also name a *directory* of protected
    files: ``.mcp-tokens/`` holds one token file per server, and the invariant
    is that every file under it is a credential whatever it is called.
    """
    if project_root is None:
        return None
    try:
        resolved = path.resolve()
        root = project_root.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        return None
    if not (resolved == root or root in resolved.parents):
        return None
    relative = tuple(resolved.relative_to(root).parts)
    for protected in PROTECTED_PROJECT_PATHS:
        if relative[: len(protected)] == protected:
            return "/".join(protected)
    return None


def _hardlinked_to_protected(path: Path, project_root: Path | None) -> str | None:
    """The protected project file *path* is a hard link to, if any.

    ``protected_write`` matches by name and ``path.resolve()`` follows
    symlinks, but a hard link shares the inode under its own innocent name and
    no name check or resolution can see it: ``ln config.toml workspace/lnk``
    followed by ``echo x >> workspace/lnk`` writes the config through a write
    the zoning calls ordinary. Mirrors ``FilesTool._links_protected`` — stat
    the target and compare ``(st_dev, st_ino)`` against every protected
    project path — so both write paths refuse the same trick.
    """
    if project_root is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    if stat.st_nlink <= 1:
        return None
    identity = (stat.st_dev, stat.st_ino)
    for protected in sorted(PROTECTED_PROJECT_PATHS):
        candidate = project_root.joinpath(*protected)
        try:
            other = candidate.stat()
        except OSError:
            continue
        if (other.st_dev, other.st_ino) == identity:
            return "/".join(protected)
    return None


def _approval_project_path(path: Path, project_root: Path | None) -> str | None:
    """The approval directory inside the project that *path* sits under, if any.

    Same resolution rule as :func:`_protected_project_path`, but matching a
    prefix rather than one exact file: anything under ``data/skills`` or
    ``data/agents`` is a skill or agent definition file, or a file it points at.
    """
    if project_root is None:
        return None
    try:
        resolved = path.resolve()
        root = project_root.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        return None
    if not (resolved == root or root in resolved.parents):
        return None
    relative = tuple(resolved.relative_to(root).parts)
    for approval in APPROVAL_SUBPATHS:
        if relative[: len(approval)] == approval:
            return "/".join(approval)
    return None


def protected_write(path: Path, project_root: Path | None = None) -> str | None:
    """What a write to *path* trips, if anything, under the protected-path rules.

    Returns the protected basename (``.bashrc``, ``id_rsa``, …), subpath
    (``.git/hooks``, …) or project state file (``data/whitelist.json``) that
    makes the write a deny, else ``None``.

    :class:`lumi.tools.files.FilesTool` calls this so both write paths agree
    on what is sacred: a hook file is off-limits through ``run_shell``, so it
    has to be off-limits through the files tool too — otherwise widening
    ``tools.files.writable`` would quietly reopen what the deny list closed.
    *project_root* keeps the shell's scoping rule: a ``.ssh`` directory
    *inside* the project is the owner's own business, one outside it is not.
    """
    if path.name in PROTECTED_BASENAMES:
        return path.name
    subpath = _has_protected_subpath(path)
    if subpath is not None:
        return subpath
    project_path = _protected_project_path(path, project_root)
    if project_path is not None:
        return project_path
    if project_root is not None and not _is_within(path, project_root):
        return next((name for name in path.parts if name in PROTECTED_BASENAMES), None)
    return None


def _is_secret_name(name: str) -> bool:
    """Whether *name* marks a file whose contents are credentials."""
    if name in SECRET_FILE_BASENAMES:
        return True
    # .env.local, .env.production, .envrc — dotenv files under any spelling.
    if name.startswith(".env"):
        return True
    if name.endswith(SECRET_FILE_SUFFIXES):
        return True
    # A rotated private key: id_rsa.old, id_ed25519.bak. Split on the first
    # dot so `id_rsa.old` is the stem `id_rsa` plus an extension, while the
    # plain key name itself keeps coming from the basename set above.
    stem, dot, _ext = name.partition(".")
    return bool(dot) and stem in PRIVATE_KEY_STEMS and not name.endswith(".pub")


#: Metacharacters a shell glob expands before the command runs.
_GLOB_METACHARS: frozenset[str] = frozenset("*?[]")


def _glob_can_match_leading_dot(pattern: str) -> bool:
    """Whether a shell would let *pattern* match a name beginning with a dot.

    ``fnmatch`` lets ``*`` and ``?`` match a leading dot; a shell does not.
    Only a literal ``.`` at the start of the pattern does (plus a brace
    expansion or bracket expression that can produce one, and an escaped
    lead this layer cannot see through). Without this, ``cat *.env`` reported
    a match with ``.env`` that the shell would never produce.
    """
    if not pattern:
        return False
    first = pattern[0]
    if first == ".":
        return True
    if first in "*?":
        return False
    # Conservative: `[.]env` may name a period on some shells, and an escaped
    # lead is opaque to this layer. `fnmatch` does not expand braces, so a
    # leading `{` cannot reach a dotfile through this check anyway.
    return first in "[\\"


def _globbed_secret(word: str) -> str | None:
    """The secret *word*'s glob pattern could expand to, if any.

    The read guard is existence-aware: ``grep -rn .env .`` names a secret file
    without reading it and stays free, because the *literal* name does not
    exist as a file. A glob hides behind the same rule — ``cat ../.en*`` and
    ``cat ../.en[v]`` name no file that exists literally, and the shell then
    expands the pattern into the real secret at run time. Match the pattern
    against every known secret name instead: if one fits, the expansion can
    name a credential and the command asks.

    Dotfile secrets are matched only by patterns a shell would let reach a
    leading dot; ``*.env`` does not match ``.env`` in a shell and does not ask
    here either. A broad pattern such as ``*`` still matches non-dot
    credential names (``id_rsa``, ``credentials.json``), because it really can
    expand to one of those.
    """
    if not (_GLOB_METACHARS & set(word)):
        return None
    name = word.rsplit("/", 1)[-1]
    dot_allowed = _glob_can_match_leading_dot(name)
    for secret in SECRET_FILE_BASENAMES:
        if secret.startswith(".") and not dot_allowed:
            continue
        if fnmatch.fnmatchcase(secret, name):
            return secret
    for system_secret in SYSTEM_SECRET_PATHS:
        if fnmatch.fnmatchcase(system_secret.rsplit("/", 1)[-1], name):
            return system_secret.rsplit("/", 1)[-1]
    # `.env*` covers the dotenv spellings _is_secret_name catches by prefix.
    if name.startswith(".env"):
        return name
    return None


def credential_dir(path: Path) -> tuple[str, Path] | None:
    """The credential directory *path* lives in, if it lives in one.

    ``~/.aws/credentials`` and ``~/.ssh/config`` hold live secrets under
    names that give nothing away, so the basename list never sees them.
    Naming the directory catches every file inside it, at any depth.

    Returns the directory's name and the directory itself, so a caller can
    ask whether the directory is there.
    """
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        resolved = path
    for candidate in (path, resolved):
        parts = candidate.parts
        for index in range(len(parts) - 1, -1, -1):
            if parts[index] in CREDENTIAL_DIRS:
                return parts[index], Path(*parts[: index + 1])
    return None


def read_guard(path: Path) -> str | None:
    """The credential *path* exposes, if a read of it would expose one.

    Same rules as :func:`protected_read`, but existence-aware, because the two
    kinds of guard differ in what "it is there" means. A secret *file* only
    matters if it exists: ``grep -rn .env .`` names the file without reading
    it, and refusing that would break a normal source-code lookup. A secret
    *directory* matters as soon as the directory is there, because every file
    inside it is a credential — and the file that was named may not be the one
    that exists.
    """
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        resolved = path
    for candidate in (path, resolved):
        if os.path.normpath(str(candidate)) in SYSTEM_SECRET_PATHS:
            return str(candidate)
        if _is_secret_name(candidate.name) and _exists(candidate):
            return candidate.name
        # Per-chat state (finding A): readable state files are as much another
        # chat's data as a credential is, so the read side refuses them too,
        # not only the write side.
        if _has_protected_subpath(candidate) in {"data/memory", "data/history"} and _exists(
            candidate
        ):
            return _has_protected_subpath(candidate)
    # A credential directory: the guard is the directory being there, not the
    # named file, because the file that exists inside it may be another one.
    found = credential_dir(path)
    if found is not None and _exists(found[1]):
        return f"{found[0]}/"
    return None


def _foreign_upload(path: Path, project_root: Path, chat_id: int | str | None) -> str | None:
    """The *other* chat whose upload directory *path* sits in, if any.

    ``workspace/uploads/<chat_id>/`` is per chat on every other surface — the
    files, explore and ocr tools all refuse another chat's directory — so the
    shell must refuse it too, or ``cat workspace/uploads/42/f.pdf`` reads back
    what the files tool just turned away (R5). ``None`` (the local CLI, which
    has no chat) is not restricted.
    """
    if chat_id is None:
        return None
    uploads = project_root / "workspace" / "uploads"
    try:
        relative = path.resolve().relative_to(uploads.resolve())
    except (OSError, ValueError):
        return None
    if relative.parts and relative.parts[0] != str(chat_id):
        return relative.parts[0]
    return None


def _read_deny(target: Path, project_root: Path, chat_id: int | str | None) -> Verdict | None:
    """The verdict that stops a *read* of *target*, if it trips one.

    Both read guards in one place, so the read-only pass, an interpreter's
    quoted span and the sources of a mutating command all refuse exactly the
    same paths: another chat's uploads, a credential, or protected per-chat
    state.
    """
    if (foreign := _foreign_upload(target, project_root, chat_id)) is not None:
        return Verdict(
            Tier.DENY,
            f"workspace/uploads/{foreign} belongs to another chat, so its "
            "contents are not handed to commands",
            "zone:foreign-upload-read",
        )
    if (guard := read_guard(target)) is not None:
        return Verdict(
            Tier.DENY,
            f"{guard} holds credentials or is protected "
            "state, so its contents are not handed to commands",
            "zone:secret-read",
        )
    return None


def _uploads_relocation(source: Path, project_root: Path) -> Verdict | None:
    """The verdict that stops a mutating command reading the uploads *tree*.

    ``_foreign_upload`` only speaks about a path inside one chat's directory,
    so the tree itself — and anything that contains it — came back ``None``
    from every guard: ``mv uploads out`` and ``tar cf out.tgz uploads`` copy
    or move every chat's documents at once, landing them outside the prefix
    the read guard checks against. A source *inside* the tree is left to the
    per-file guards, so a chat writing into its own uploads stays free.
    """
    uploads = project_root / "workspace" / "uploads"
    try:
        resolved = source.resolve()
        root = uploads.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        return None
    if resolved == root or resolved in root.parents:
        return Verdict(
            Tier.DENY,
            "the uploads tree holds every chat's documents; relocating it would "
            "move other chats' files out of the guarded prefix",
            "zone:foreign-upload-read",
        )
    return None


def protected_read(path: Path) -> str | None:
    """What a *read* of *path* trips, if anything, under the secret-file rules.

    Returns the name that makes the read a deny (``.env``, ``id_rsa``, …) or
    ``None``. The counterpart to :func:`protected_write`: that one stops a
    secret file being changed, this one stops it being *shown* — the env scrub
    strips ``OPENAI_API_KEY`` from the child process, but ``cat .env`` puts the
    same value straight into the tool result, and only a read-side guard closes
    that hole.

    Checks the path as written as well as the resolved one, so a symlink with
    an innocent name pointing at ``.env`` is caught the same way the write
    guard catches one pointing at ``.bashrc``.
    """
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - broken symlink loop
        resolved = path
    for candidate in (path, resolved):
        if os.path.normpath(str(candidate)) in SYSTEM_SECRET_PATHS:
            return candidate.name
        if _is_secret_name(candidate.name):
            return candidate.name
    # A file inside a credential directory is a credential whatever it is
    # called: ~/.aws/credentials and ~/.ssh/config give nothing away in
    # the filename, so the basename list above never sees them.
    found = credential_dir(path)
    if found is not None:
        return f"{found[0]}/"
    return None


def _clobbered(program: str, tokens: list[str], destinations: list[Path]) -> list[Path]:
    """The subset of *destinations* that already exist and would lose content."""
    hits: list[Path] = []
    for dest in destinations:
        try:
            resolved = dest.resolve()
        except OSError:  # pragma: no cover - broken symlink loop
            resolved = dest
        if not _exists(resolved):
            continue
        if resolved.is_dir() and program in SINGLE_SOURCE_DEST_COMMANDS:
            sources = _operands(tokens)[:-1]  # the last operand is the destination
            for source in sources:
                name = Path(source).name
                candidate = resolved / name if name else resolved
                if _exists(candidate):
                    hits.append(candidate)
        else:
            hits.append(resolved)
    return hits


# --------------------------------------------------------------------------- #
# The classifier
# --------------------------------------------------------------------------- #


def _expand_tilde(tokens: list[str], home: Path | None) -> list[str]:
    """Rewrite a leading ``~`` in each token to the directory it means."""
    if home is None:
        return tokens
    out: list[str] = []
    for token in tokens:
        if token == "~":
            out.append(str(home))
        elif token.startswith("~/") or token.startswith("~\\"):
            out.append(str(home) + token[1:])
        else:
            out.append(token)
    return out


def explain(
    command: str,
    *,
    cwd: Path,
    project_root: Path,
    home: Path | None = None,
    write_root: Path | None = None,
    extra_deny: tuple[str, ...] | list[str] = (),
    extra_confirm: tuple[str, ...] | list[str] = (),
    session_start: float | None = None,
    tilde_home: Path | None = None,
    chat_id: int | str | None = None,
    mode: str | Mode | None = None,
) -> list[Verdict]:
    """Every rule that fires for *command*, in table order.

    :func:`classify` folds this into a single verdict. Exposed so the policy can
    be inspected by ``/doctor`` and asserted on in tests.

    :param write_root: the directory writes are allowed to land in. Defaults to
        *project_root*, which is the old behaviour and the right one for a
        library test; the shell tool passes its workspace instead.

    :param session_start: wall-clock start of this run. A script created or
        changed at or after this moment is treated as authored during the
        session, so executing it asks for approval. Defaults to
        :data:`SESSION_START`.

    :param tilde_home: what ``~`` means to the command. The shell pins
        ``HOME`` to the project root, so ``cat ~/notes`` reads a project file,
        not one in the owner's real home. Defaults to *home* (the real home
        directory), which is right for a caller that does not pin it.

    :param chat_id: the chat the command runs for, if any. Another chat's
        ``workspace/uploads/<id>/`` is refused on read, the way the files and
        explore tools refuse it. ``None`` (the local CLI) is not restricted.

    :param mode: the permission mode (:class:`Mode`). In ``bypass-sudo`` the
        two privilege-escalation deny rules are lifted; the other modes do not
        change what :func:`explain` reports — the mode folding happens once,
        in :func:`classify`, so ``explain`` keeps showing what *would* have
        fired.
    """
    resolved_mode = parse_mode(mode)
    verdicts: list[Verdict] = []
    command = command.strip()
    if not command:
        return [Verdict(Tier.DENY, "empty command", "empty")]

    if write_root is None:
        write_root = project_root

    # 0. Your own rules take precedence over the built-ins.
    #    The regex tables run twice: on the command as it arrived (your
    #    patterns see the text you wrote) and on a flattened copy that keeps
    #    heredoc bodies as `;`-joined lines. Anchored rules - `rm -rf /$` -
    #    would otherwise miss a heredoc body, because a line inside a body
    #    ends with a newline that `$` (without MULTILINE) cannot see. When
    #    there is nothing to flatten the two copies are the same text and the
    #    tables run once.
    rewritten, heredocs = _normalize_multiline(command)
    bodies = ";".join(heredoc.body.replace("\n", ";") for heredoc in heredocs if heredoc.body)
    flattened = f"{rewritten};{bodies}" if bodies else rewritten
    for text in dict.fromkeys((command, flattened)):
        for pattern in extra_deny:
            try:
                if re.search(pattern, text):
                    verdicts.append(
                        Verdict(Tier.DENY, f"matches extra_deny {pattern!r}", "extra_deny")
                    )
            except re.error:
                log.warning("extra_deny is not a valid regex, ignoring: %r", pattern)
        for pattern in extra_confirm:
            try:
                if re.search(pattern, text):
                    verdicts.append(
                        Verdict(Tier.CONFIRM, f"matches extra_confirm {pattern!r}", "extra_confirm")
                    )
            except re.error:
                log.warning("extra_confirm is not a valid regex, ignoring: %r", pattern)

    # 1. Hard denies. bypass-sudo lifts the two privilege-escalation rules —
    #    that mode's whole point — and leaves every other deny standing.
    deny_rules: list[DenyRule] = DENY_RULES
    if resolved_mode is Mode.BYPASS_SUDO:
        deny_rules = [rule for rule in DENY_RULES if rule not in PRIVILEGE_RULES]
    for text in dict.fromkeys((command, flattened)):
        for pattern, reason in deny_rules:
            if pattern.search(text):
                verdicts.append(Verdict(Tier.DENY, reason, pattern.pattern[:48]))

    # 2. Confirm-worthy commands.
    for text in dict.fromkeys((command, flattened)):
        for pattern, reason in CONFIRM_RULES:
            if pattern.search(text):
                verdicts.append(Verdict(Tier.CONFIRM, reason, pattern.pattern[:48]))

    # Everything structural below runs on the folded line: unquoted newlines
    # became `;`, so each line is judged as the command it really is, and the
    # heredoc bodies are out of the token stream where they would otherwise be
    # read as operands of the command that introduced them.
    for heredoc in heredocs:
        if not heredoc.terminated:
            verdicts.append(
                Verdict(
                    Tier.CONFIRM,
                    "a heredoc has no terminator, so its body cannot be determined",
                    "heredoc:unterminated",
                )
            )
    tokens = tokenize(rewritten)
    # Expand ``~`` the way the command will see it, before any path is
    # resolved. The child process gets HOME pinned to the project root, so
    # judging ``~/.aws/credentials`` against the owner's real home would
    # refuse a read of a file the command cannot even open.
    tokens = _expand_tilde(tokens, tilde_home if tilde_home is not None else home)

    # 3. Structural checks. These beat the regex tables because they see the
    #    actual token structure, so `ls -> f` and `cmd 2>&1` are not mistaken
    #    for redirections the way a `>` pattern would.
    for index, token in enumerate(tokens):
        if token != "|" or index + 1 >= len(tokens):
            continue
        target = _unwrap_program(tokens[index + 1 :])
        if target in PIPE_TARGETS:
            verdicts.append(Verdict(Tier.DENY, f"piping into {target}", "pipe-to-interpreter"))

    # 4. Resolve the directory the command really runs in. `cd .. && rm -rf data`
    #    is the whole reason this exists: judging `data` against the workspace
    #    would miss that the shell is one level up when it is deleted. The
    #    redirection and zoning checks below both judge targets against it.
    base = effective_cwd(tokens, cwd, home)
    if base is None:
        verdicts.append(
            Verdict(
                Tier.CONFIRM,
                "changes directory in a way that cannot be followed, so the target is unknown",
                "cwd:unfollowable",
            )
        )
        base = cwd

    # 4b. Walk the segments, and walk into an interpreter's inline script: the
    #     commands inside `bash -c '...'` are executed exactly as written, so
    #     they get the same zoning as commands on the line itself. The script's
    #     own token is flagged on its segment so the zoning below judges code as
    #     code instead of as one nonsense path.
    tilde_home_for_tokens = tilde_home if tilde_home is not None else home

    def inline_segments(
        line: list[str], depth: int, line_base: Path
    ) -> list[tuple[list[str], int | None, Path]]:
        out: list[tuple[list[str], int | None, Path]] = []
        for segment in _segments(line):
            inline = _inline_script_value(segment)
            if inline is None:
                inline = _wrapper_script_value(segment)
            if inline is None:
                inline = _inline_program_value(segment)
            if inline is None:
                out.append((segment, None, line_base))
                continue
            out.append((segment, inline[0], line_base))
            if depth >= _MAX_INLINE_DEPTH:
                # Deeper than the policy follows: real bash runs every layer
                # we stop at, so the blob must not be judged as one workspace
                # path. Ask, the same way an unfollowable `cd` asks.
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        "the script nests deeper than the policy follows, so "
                        "what it does cannot be determined",
                        "target:variable",
                    )
                )
                continue
            inner = _expand_tilde(_script_tokens(inline[1]), tilde_home_for_tokens)
            # A pipe into an interpreter inside the script is the same deny as
            # one on the line itself; the structural check above never sees it
            # because to it the whole script is one token.
            for index, token in enumerate(inner):
                if token != "|" or index + 1 >= len(inner):
                    continue
                target = _unwrap_program(inner[index + 1 :])
                if target in PIPE_TARGETS:
                    verdicts.append(
                        Verdict(Tier.DENY, f"piping into {target}", "pipe-to-interpreter")
                    )
            # A `cd` inside the script moves the *script's* shell, not the
            # outer one: `bash -c 'cd /etc && rm -rf X'` deletes in /etc
            # exactly like the bare line, so the inner line gets its own base.
            inner_base = effective_cwd(inner, line_base, home)
            if inner_base is None:
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        "changes directory in a way that cannot be followed, so "
                        "the target is unknown",
                        "cwd:unfollowable",
                    )
                )
                inner_base = line_base
            out.extend(inline_segments(inner, depth + 1, inner_base))
        return out

    zoned_segments = inline_segments(tokens, 0, base)

    # 4c. A heredoc body is data to the shell but code to the command that
    #     feeds on it: `python3 <<'EOF'` runs the body exactly like a `-c`
    #     script, so it gets the same walk. A data heredoc (`cat > notes.md
    #     <<EOF`) needs nothing here - the regex tables above already judged
    #     its body, and the write it lands in is zoned by the redirection
    #     check below.
    if heredocs:
        heredoc_segments = [
            segment
            for segment in _segments(tokens)
            if any(
                segment[position] == "<" and segment[position + 1] == "<"
                for position in range(len(segment) - 1)
            )
        ]
        for index, heredoc in enumerate(heredocs):
            segment = heredoc_segments[index] if index < len(heredoc_segments) else []
            if _unwrap_program(segment) not in INTERPRETERS:
                continue
            inner = _expand_tilde(_script_tokens(heredoc.body), tilde_home_for_tokens)
            zoned_segments.extend(inline_segments(inner, 1, base))

    # 5. Redirections write files too, and this is where "creates" and
    #    "clobbers" part ways: `> new.txt` inside the workspace just runs,
    #    `> existing.txt` asks, and anything aimed out of the workspace asks
    #    (or denies) exactly like a path operand would.
    for index, token in enumerate(tokens):
        if token not in _REDIRECTS:
            continue
        # shlex splits "->" into "-" and ">", so an arrow in a human-written
        # command would otherwise look like a redirection. `2>file` is a real
        # redirect and is preceded by the fd number, not by a bare dash.
        if index > 0 and tokens[index - 1] == "-":
            continue
        destination = tokens[index + 1] if index + 1 < len(tokens) else ""
        if not destination:
            verdicts.append(Verdict(Tier.CONFIRM, "redirect with no destination", "redirect-write"))
            continue
        target_path = _absolute(destination, base, home)
        if _is_dev_sink(target_path):
            continue  # /dev/null destroys nothing
        try:
            resolved = target_path.resolve()
        except OSError:  # pragma: no cover - broken symlink loop
            resolved = target_path
        zone = _zone(target_path, project_root, home)
        if zone == "system":
            verdicts.append(
                Verdict(
                    Tier.DENY, f"would modify the system path {target_path}", "zone:system-write"
                )
            )
        elif not _is_within(resolved, write_root):
            if zone == "home":
                reason = f"would write inside your home directory ({target_path})"
                rule = "zone:home-write"
            elif zone == "outside":
                reason = f"would write outside the project ({target_path})"
                rule = "zone:outside-write"
            else:
                reason = (
                    f"would write outside the workspace ({target_path}); the workspace is "
                    f"{write_root.name or write_root}"
                )
                rule = "zone:outside-workspace"
            verdicts.append(Verdict(Tier.CONFIRM, reason, rule))
        elif token == ">" and _exists(resolved):
            verdicts.append(
                Verdict(
                    Tier.CONFIRM,
                    f"overwriting {target_path.name} by redirecting output into it",
                    "redirect-write",
                )
            )
        # `>>` (append) and a `>` onto a name that does not exist yet, both
        # inside the workspace: nothing to lose, so nothing to ask.

    # 6. Path zoning, one segment at a time. Judging the whole line as a single
    #    command is what lets `cd ..` look like a write target and what makes
    #    `cp a b` ambiguous about which operand is the destination.
    for segment, inline_script, segment_base in zoned_segments:
        segment_program = _unwrap_program(segment)
        if segment_program in _CD_COMMANDS:
            continue  # already accounted for in effective_cwd
        # The privilege regexes anchor `sudo` to the line start or a separator,
        # so the deny table never sees it behind a delegating wrapper —
        # `env sudo useradd x` judged as `env` and ran. The unwrapped program
        # is what actually executes, so judge it here, lifted only in
        # bypass-sudo mode (which lifts the regex rules for the same reason).
        if segment_program in PRIVILEGE_PROGRAMS and resolved_mode is not Mode.BYPASS_SUDO:
            verdicts.append(
                Verdict(
                    Tier.DENY,
                    f"privilege escalation via {segment_program}",
                    "privilege:effective-program",
                )
            )
        segment_mutating = (
            (segment_program not in READ_ONLY_COMMANDS)
            or any(token in _REDIRECTS for token in segment)
            or not segment_program
        )
        # `find` is a read until someone hands it -delete or -exec.
        if segment_program in READ_ONLY_UNLESS and READ_ONLY_UNLESS[segment_program] & set(segment):
            segment_mutating = True
        if not segment_mutating:
            # Reading is where the env scrub leaks: `cat ../.env` names no
            # write target, so the zoning below never runs for it, yet the
            # output is exactly the secret the scrub exists to hide. Judge the
            # operands of read-only segments against the secret rules before
            # skipping. `read_guard` is existence-aware, so a search *for* the
            # string `.env` (`grep -rn .env .`) stays a search, not a read.
            if _recursive_upload_scan(
                segment, segment_program, segment_base, project_root, chat_id
            ):
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        "recursive search may read another chat's uploads; "
                        "approve the directory walk to continue",
                        "zone:recursive-upload-read",
                    )
                )
            for word in _operands(segment):
                # A command substitution is a nested command this policy never
                # tokenised: `echo "$(cat /etc/shadow)"` and "echo `cat
                # /etc/shadow`" read through it while the operand walk sees one
                # opaque word. The mutating branch escalates any `$` for the
                # same reason; here only substitutions escalate, so
                # `grep -r $PATTERN .` stays free.
                if "$(" in word or "`" in word:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            "reads through a command substitution, so which file is "
                            "read cannot be determined",
                            "read:substitution",
                        )
                    )
                    continue
                if (globbed := _globbed_secret(word)) is not None:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"the pattern may expand into a secret file ({globbed}); "
                            "approve to read what it matches",
                            "read:glob-secret",
                        )
                    )
                    continue
                target = _absolute(word, segment_base, home)
                denied = _read_deny(target, project_root, chat_id)
                if denied is not None:
                    verdicts.append(denied)
                    continue
                # The read side has the same confinement as the write side: a
                # read-only command may read inside the project, and it may
                # read a system path (that is how `cat /etc/passwd` works),
                # but a read of anything else on the machine is the owner's
                # business, not the model's. The files and explore tools
                # already refuse such a path outright; asking here is the same
                # boundary, with the shell's usual tap instead of an error.
                if not _exists(target):
                    continue
                try:
                    resolved_target = target.resolve()
                except OSError:  # pragma: no cover - broken symlink loop
                    resolved_target = target
                if _is_within(resolved_target, project_root):
                    continue
                if _zone(target, project_root, home) == "system":
                    continue
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        f"reads a path outside the project ({target})",
                        "zone:outside-read",
                    )
                )
            # A value glued to a flag is read exactly like an operand, and
            # `_operands` never sees it - `grep -fuploads/42/notes.md p .`
            # prints another chat's file, `grep -f../.env p .` reads the
            # credentials, with no word on this line that looks like a path.
            # Judged only against the read rules, so a flag word that resolves
            # to nothing costs one existence check.
            for word in _flag_borne_words(segment):
                if "$(" in word or "`" in word:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            "reads through a command substitution, so which file is "
                            "read cannot be determined",
                            "read:substitution",
                        )
                    )
                    continue
                if (globbed := _globbed_secret(word)) is not None:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"the pattern may expand into a secret file ({globbed}); "
                            "approve to read what it matches",
                            "read:glob-secret",
                        )
                    )
                    continue
                denied = _read_deny(_absolute(word, segment_base, home), project_root, chat_id)
                if denied is not None:
                    verdicts.append(denied)
            # A command classified read-only can still name its output as an
            # operand (`sed -i`, `sort -o`, `uniq in out`). Judge only those
            # actual outputs, so the input file beside them stays a read.
            # Resolved against the segment's own base, like every other target:
            # `cd data/skills/x && sed -i ... SKILL.md` writes the skill, not a
            # file beside the original working directory.
            for target in dict.fromkeys(_readonly_write_targets(segment, segment_base, home)):
                try:
                    resolved = target.resolve()
                except OSError:  # pragma: no cover - broken symlink loop
                    resolved = target
                zone = _zone(resolved, project_root, home)
                guard = protected_write(resolved, project_root)
                if guard is not None:
                    verdicts.append(
                        Verdict(
                            Tier.DENY,
                            f"{guard} is protected; this command would write it",
                            "zone:protected-write",
                        )
                    )
                elif (linked := _hardlinked_to_protected(resolved, project_root)) is not None:
                    verdicts.append(
                        Verdict(
                            Tier.DENY,
                            f"{linked} is protected; writing through a hard link to it "
                            "is the same write",
                            "zone:protected-state",
                        )
                    )
                elif (approval_path := _approval_project_path(resolved, project_root)) is not None:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"{approval_path} holds instruction files that are read into "
                            "every chat's system prompt; a write there asks first",
                            "zone:approval-state",
                        )
                    )
                elif zone == "system":
                    # The same ladder the mutating branch applies: these output
                    # flags are writes like any other, so `sort -o /etc/x` is
                    # refused, not waved through because `sort` prints to stdout.
                    verdicts.append(
                        Verdict(
                            Tier.DENY,
                            f"would modify the system path {target}",
                            "zone:system-write",
                        )
                    )
                elif not _is_within(resolved, write_root):
                    # Name the zone that applies, so a symlink out of the
                    # workspace keeps its tap under accept-edits: that rule
                    # only waves through edits that stay inside the project.
                    if zone == "home":
                        verdicts.append(
                            Verdict(
                                Tier.CONFIRM,
                                f"would write inside your home directory ({target})",
                                "zone:home-write",
                            )
                        )
                    elif zone == "outside":
                        verdicts.append(
                            Verdict(
                                Tier.CONFIRM,
                                f"would write outside the project ({target})",
                                "zone:outside-write",
                            )
                        )
                    else:
                        verdicts.append(
                            Verdict(
                                Tier.CONFIRM,
                                f"would write outside the workspace ({target}); the workspace "
                                f"is {write_root.name or write_root}",
                                "zone:outside-workspace",
                            )
                        )
                elif _exists(resolved):
                    # Creation is free, overwrite asks — the mutating branch's
                    # own rule, applied to the output operand of a command that
                    # wears a read-only name.
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"would overwrite an existing file ({target})",
                            "overwrite:existing",
                        )
                    )
            continue
        # Per segment, not per line: in `cd .. && rm -rf data` the line's first
        # program is `cd`, and reading the delete as non-recursive because of
        # that would drop it from the deny tier.
        recursive_delete = segment_program == "rm" and any(
            token.startswith("-") and "r" in token for token in segment
        )

        # A target built from a variable or command substitution resolves to
        # something this policy never sees: `mv a $DEST` and
        # `python3 -c "open('$OUT','w')"` both name an in-project path on the
        # command line and a different one at run time. Guessing here would
        # wave them through; escalating costs one tap, the same as an
        # unfollowable `cd`. Read-only segments never reach this, so
        # `grep -r $PATTERN .` still runs free.
        segment_redirects = any(token in _REDIRECTS for token in segment)
        script_token = segment[inline_script] if inline_script is not None else None
        # An interpreter's operand is code the interpreter will run, so
        # `bash $X` runs whatever the expansion yields - the same unknowable
        # target as `mv a $DEST`, one level further from the policy. The
        # inline script itself is left out of this operand scan in two cases
        # where it is zoned on its own: the awk family, whose program text is
        # a positional operand (`$1` in `awk '{print $1}'` is field syntax),
        # and a shell's `-c` script, which is re-tokenised as shell code, so
        # `bash -c 'echo $HOME'` stays free like `echo $HOME` while
        # `bash -c 'cp a $DEST'` asks like `cp a $DEST`. A script whose
        # program is itself a variable (`bash -c "$X"`) keeps the outer scan;
        # a non-shell interpreter keeps it too - `python3 -c "open('$OUT',
        # 'w')"` does not re-tokenise into anything the operand checks see.
        shell_script_is_zoned = (
            script_token is not None
            and segment_program in SHELL_INTERPRETERS
            and not _script_starts_with_variable(script_token)
        )
        if (
            segment_program in PATH_OPERAND_COMMANDS
            or segment_program in SCRIPT_RUNNERS
            or segment_redirects
            or inline_script is not None
        ):
            for word in [*_operands(segment), *_redirect_destinations(segment)]:
                if (
                    script_token is not None
                    and word == script_token
                    and (segment_program in INLINE_PROGRAM_COMMANDS or shell_script_is_zoned)
                ):
                    continue
                if "$" in word or "`" in word:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            "the target is built from a variable, so where it writes "
                            "cannot be determined",
                            "target:variable",
                        )
                    )
                    break
        # Command substitution inside an inline script runs a file this
        # policy never tokenised: `bash -c "$(cat fresh.sh)"` executes a
        # session-authored script while the exec:recent-script gate sees only
        # the opaque `-c` blob, and where it writes cannot be followed.
        if script_token is not None and ("$(" in script_token or "`" in script_token):
            verdicts.append(
                Verdict(
                    Tier.CONFIRM,
                    "the inline script runs a command substitution, so what it "
                    "does cannot be determined",
                    "target:variable",
                )
            )

        # The inline script's token is code, not a path: left in, `bash -c
        # 'cp NOTES.md /etc/X'` is judged as a write to a nonsense project
        # path named after the whole script. The commands inside it were
        # zoned above; here it is dropped so only real operands remain. The
        # variable check keeps the full segment except where the script is
        # zoned on its own (a shell's script, the awk program), because there
        # the inner segments already decided the same way as the bare line.
        zone_tokens = segment
        if inline_script is not None:
            zone_tokens = [*segment[:inline_script], *segment[inline_script + 1 :]]
        targets = referenced_paths(zone_tokens, segment_base, home)
        # Bare operands: `rm -rf data` names its target with no separator in it,
        # so the path-shapedness test above cannot see it. Gated on the program,
        # because `kill 1234` takes a pid and not a path.
        targets += operand_paths(zone_tokens, segment_program, segment_base, home)
        # A redirect destination is a write target even when it is a bare
        # identifier: `print "x" > f` inside an awk program writes `f` in the
        # directory the program runs in, and `cd /etc && awk ... > f` writes
        # it in /etc. Section 5 judges the line's own `>` tokens, but this
        # one sits inside one quoted token at the top level and in an inner
        # segment at all, so it was never resolved against segment_base (R11).
        targets += [
            _absolute(word, segment_base, home)
            for word in _redirect_destinations(zone_tokens)
            if word and not _path_like(word)
        ]
        # A commit message is prose. `git commit -m 'stop touching /etc'` names
        # a path the same way `rm /etc/passwd` does, and reading it as a write
        # target makes those messages impossible to commit.
        if segment_program in MESSAGE_COMMANDS:
            targets = [p for p in targets if p not in _message_paths(segment, segment_base, home)]
        # Quoted spans, for interpreters: `python3 -c "open('/etc/x','w')"`
        # names no path token at all. Scoped to the interpreter's own segment so
        # a commit message quoting a path stays a commit message.
        if segment_program in INTERPRETERS:
            segment_text = " ".join(segment)
            # The same spans are a *read* vector: `python3 -c "print(open('../.env').read())"`
            # names the secret file inside its script string, where neither the
            # write zoning nor the read-only operand skip ever looks.
            for match in _QUOTED_SPAN.finditer(segment_text):
                span = next(group for group in match.groups() if group is not None).strip()
                if not span:
                    continue
                target = _absolute(span, segment_base, home)
                denied = _read_deny(target, project_root, chat_id)
                if denied is not None:
                    verdicts.append(denied)
                elif (approval_path := _approval_project_path(target, project_root)) is not None:
                    # A bare `open('SKILL.md', 'w')` after `cd data/skills/...`
                    # names a skill file without a separator, so no target walk
                    # sees it. The quoted span is resolved at the directory the
                    # interpreter runs in, which is exactly the skill's own.
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"{approval_path} holds instruction files that are read into "
                            "every chat's system prompt; a write there asks first",
                            "zone:approval-state",
                        )
                    )
                elif (protected := _protected_project_path(target, project_root)) is not None:
                    # The same bare-name gap, one tier up: after `cd ..` a span
                    # of `open("config.toml","w")` is the project's own state
                    # file, and the write zoning never saw a path token for it.
                    verdicts.append(
                        Verdict(
                            Tier.DENY,
                            f"{protected} controls the bot's own access or configuration; "
                            "ask the owner to change it by hand",
                            "zone:protected-state",
                        )
                    )
            targets += quoted_paths(segment_text, segment_base, home)
        # What the segment *reads*, noted before the destination truncation
        # below throws the sources away: a mutating command still reads its
        # operands, and the read-only pass never runs for it, so `cp
        # data/history/-1001.jsonl workspace/leak.jsonl` — a write that stays
        # inside the workspace — used to read another chat's state with no
        # guard anywhere (R6). All but the last operand for a
        # destination-last program; otherwise every operand that is not the
        # target of a `>`, which is written rather than read.
        if segment_program in DESTINATION_LAST_COMMANDS:
            source_paths = list(targets[:-1])
        else:
            written = {
                _absolute(word, segment_base, home) for word in _redirect_destinations(zone_tokens)
            }
            source_paths = [path for path in targets if path not in written]
        # A flag's own value is read too, and it is the one source the two
        # lists above cannot see: `dd if=uploads/42/notes.md of=leak.bin` reads
        # through `if=`, where `_path_like` only follows a value that starts at
        # the root - `if=../data/history/x` was judged and `if=uploads/x` was
        # not (R5/R6).
        source_paths += [
            _absolute(word, segment_base, home) for word in _flag_borne_words(zone_tokens)
        ]

        # A hard link shares its source's inode: judged by the destination rule
        # above, `ln config.toml workspace/lnk` is a harmless write to an
        # innocent name, and every later write through the link — waved through
        # in accept-edits as an ordinary redirect — lands on the config itself.
        # Refuse to create the link in the first place. A symlink needs no
        # such gate: writes through it resolve to the real path and are judged
        # there.
        if segment_program == "ln" and not _ln_creates_symlink(segment):
            for source in source_paths:
                guard = protected_write(source, project_root)
                if guard is not None:
                    verdicts.append(
                        Verdict(
                            Tier.DENY,
                            f"cannot create a hard link to {guard}; writing through "
                            "the link would be writing it",
                            "zone:protected-link",
                        )
                    )

        # For cp/mv/ln the earlier operands are sources, so only the last path
        # is actually written to.
        if segment_program in DESTINATION_LAST_COMMANDS and targets:
            targets = [targets[-1]]

        # Overwrite, not creation, is what asks. `mv a b` clobbers only when
        # `b` is already there; a name that does not exist yet costs the owner
        # nothing to lose, so it runs without a tap.
        if segment_program in OVERWRITE_COMMANDS and targets:
            appending = segment_program == "tee" and bool({"-a", "--append"} & set(segment))
            if not appending:
                destinations = [p for p in targets if not _is_dev_sink(p)]
                for hit in _clobbered(segment_program, segment, destinations):
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"would overwrite an existing file ({hit})",
                            "overwrite:existing",
                        )
                    )

        for path in dict.fromkeys(targets):
            if _is_dev_sink(path):
                continue  # /dev/null and friends destroy nothing
            # Another chat's uploads are refused on the write side the way the
            # read side refuses them: the files tool turns the same write away,
            # and a shell operand (`cp x uploads/42/f`, the link name of `ln`)
            # must not be the way around it.
            if (
                chat_id is not None
                and (foreign := _foreign_upload(path, project_root, chat_id)) is not None
            ):
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"workspace/uploads/{foreign} belongs to another chat; "
                        "writes into another chat's uploads are refused",
                        "zone:foreign-upload-write",
                    )
                )
                continue
            zone = _zone(path, project_root, home)
            # The protected checks run against the *resolved* path as well as
            # the literal one. A symlink called `notes` pointing at `~/.bashrc`
            # is a write to a login file wearing an innocent name, and only
            # resolution can tell the difference.
            try:
                resolved = path.resolve()
            except OSError:  # pragma: no cover - broken symlink loop
                resolved = path
            protected_subpath = _has_protected_subpath(path) or _has_protected_subpath(resolved)
            protected_name = next(
                (name for name in (path.name, resolved.name) if name in PROTECTED_BASENAMES),
                None,
            )
            protected_part = any(
                name in PROTECTED_BASENAMES for name in (*path.parts, *resolved.parts)
            )
            project_state = _protected_project_path(resolved, project_root)
            if zone == "system":
                verdicts.append(
                    Verdict(Tier.DENY, f"would modify the system path {path}", "zone:system-write")
                )
            elif project_state:
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"{project_state} controls the bot's own access or configuration; "
                        "ask the owner to change it by hand",
                        "zone:protected-state",
                    )
                )
            elif (linked := _hardlinked_to_protected(resolved, project_root)) is not None:
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"{linked} is protected; writing through a hard link to it "
                        "is the same write",
                        "zone:protected-state",
                    )
                )
            elif protected_name or (zone != "project" and protected_part):
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"{protected_name or path.name} holds credentials or runs code on login; "
                        "leaving it alone",
                        "zone:protected-file",
                    )
                )
            elif protected_subpath:
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"{protected_subpath} inside the project is protected "
                        "state (it decides what runs, or what the bot remembers)",
                        "zone:protected-subpath",
                    )
                )
            elif (approval_path := _approval_project_path(resolved, project_root)) is not None:
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        f"{approval_path} holds instruction files that are read into "
                        "every chat's system prompt; a write there asks first",
                        "zone:approval-state",
                    )
                )
            elif not _is_within(path, write_root):
                # Name the reason that actually applies. Home and outside-the-
                # project writes used to fall into the workspace branch, whose
                # rule accept-edits waves through.
                if zone == "home":
                    if recursive_delete:
                        verdicts.append(
                            Verdict(
                                Tier.DENY,
                                f"recursive delete inside your home directory ({path})",
                                "zone:home-recursive-delete",
                            )
                        )
                    else:
                        verdicts.append(
                            Verdict(
                                Tier.CONFIRM,
                                f"would write inside your home directory ({path})",
                                "zone:home-write",
                            )
                        )
                elif zone == "outside":
                    if recursive_delete:
                        verdicts.append(
                            Verdict(
                                Tier.DENY,
                                f"recursive delete outside the project ({path})",
                                "zone:outside-delete",
                            )
                        )
                    else:
                        verdicts.append(
                            Verdict(
                                Tier.CONFIRM,
                                f"would write outside the project ({path})",
                                "zone:outside-write",
                            )
                        )
                elif recursive_delete:
                    verdicts.append(
                        Verdict(
                            Tier.DENY,
                            f"recursive delete outside the workspace ({path})",
                            "zone:outside-workspace-delete",
                        )
                    )
                else:
                    verdicts.append(
                        Verdict(
                            Tier.CONFIRM,
                            f"would write outside the workspace ({path}); the workspace is "
                            f"{write_root.name or write_root}",
                            "zone:outside-workspace",
                        )
                    )

        # A redirect names its destination on the other side of `>`, where the
        # per-segment target walk above only sees it when it looks like a path:
        # `cd data/skills/x && echo pwned > SKILL.md` writes a skill body with
        # a bare name. Judge every redirect destination at the segment's own
        # base, so an inner `cd` cannot move the write out from under the
        # approval rule. Path-shaped destinations were judged above already;
        # the final dedup folds the two findings into one.
        for path in dict.fromkeys(
            _absolute(word, segment_base, home) for word in _redirect_destinations(zone_tokens)
        ):
            if _is_dev_sink(path):
                continue
            # The same write-side refusal for a destination only the redirect
            # spelled out; the final dedup folds this into the target-loop
            # verdict when both walks saw the same path.
            if (
                chat_id is not None
                and (foreign := _foreign_upload(path, project_root, chat_id)) is not None
            ):
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"workspace/uploads/{foreign} belongs to another chat; "
                        "writes into another chat's uploads are refused",
                        "zone:foreign-upload-write",
                    )
                )
                continue
            approval_path = _approval_project_path(path, project_root)
            if approval_path is not None:
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        f"{approval_path} holds instruction files that are read into "
                        "every chat's system prompt; a write there asks first",
                        "zone:approval-state",
                    )
                )
            elif (linked := _hardlinked_to_protected(path, project_root)) is not None:
                # A redirect destination is a write target the first ladder may
                # not have seen as a path token; a hard link under it is the
                # protected file wearing another name.
                verdicts.append(
                    Verdict(
                        Tier.DENY,
                        f"{linked} is protected; writing through a hard link to it "
                        "is the same write",
                        "zone:protected-state",
                    )
                )

        # Judged after the write zoning, so a path that is both stays described
        # as the write it also is; a read-only source of a mutating command
        # has no write verdict of its own, which is the whole gap this closes.
        # The segment's bare operands are fed through as well, exactly like the
        # read-only branch feeds its own: `xargs -a .env` and the stdin
        # redirect `done < .env` name their source with nothing path-shaped
        # about it, so neither `referenced_paths` nor the program-gated
        # operand walk above ever saw it. The destination of a destination-last
        # command is deliberately not carved out by position — for
        # `tar cf out.tgz uploads` the last operand is the source, not the
        # destination — and a destination that trips a read guard is one the
        # write side refuses anyway, so feeding it only ever tightens.
        read_sources = [
            *source_paths,
            *(_absolute(word, segment_base, home) for word in _operands(segment)),
        ]
        for source in dict.fromkeys(read_sources):
            denied = _read_deny(source, project_root, chat_id)
            if denied is None and chat_id is not None:
                denied = _uploads_relocation(source, project_root)
            if denied is not None:
                verdicts.append(denied)

    # 7. Executing a script authored during this run is the write-then-run half
    #    of a prompt injection: fetched content can talk the model into writing
    #    a program, and without this the shell would run it with no tap of its
    #    own. Scripts that predate this process remain free.
    if session_start is None:
        session_start = SESSION_START
    authored_here = _command_write_targets(tokens, base, home)
    for segment, _, segment_base in zoned_segments:
        candidates = [
            *script_paths(segment, segment_base, home),
            _direct_script(segment, segment_base, home),
        ]
        for script in candidates:
            if script is None:
                continue
            if script in authored_here or _written_since(script, session_start):
                verdicts.append(
                    Verdict(
                        Tier.CONFIRM,
                        f"runs {script.name}, which was created or changed during this session",
                        "exec:recent-script",
                    )
                )

    # The same write can be found twice now - once as a quoted span, once by
    # zoning the re-tokenised inline script - and one finding deserves one
    # verdict. Order-preserving so tests and /doctor see stable output.
    deduped: list[Verdict] = []
    seen: set[tuple[Tier, str, str]] = set()
    for item in verdicts:
        key = (item.tier, item.reason, item.rule)
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def classify(
    command: str,
    *,
    cwd: Path,
    project_root: Path,
    home: Path | None = None,
    ask_before_risky: bool = True,
    write_root: Path | None = None,
    extra_deny: tuple[str, ...] | list[str] = (),
    extra_confirm: tuple[str, ...] | list[str] = (),
    session_start: float | None = None,
    tilde_home: Path | None = None,
    chat_id: int | str | None = None,
    mode: str | Mode | None = None,
) -> Verdict:
    """Fold every matching rule into one verdict; the strictest tier wins.

    The *mode* is the owner's dial on the CONFIRM tier (:class:`Mode`): the
    deny tier is decided by the tables and survives every mode but
    ``bypass-sudo``'s lifted sudo rules.
    """
    if len(command) > COMMAND_LENGTH_CAP:
        return Verdict(
            Tier.CONFIRM,
            f"the command is {len(command)} characters, past the {COMMAND_LENGTH_CAP} "
            "the policy analyses; approve it by hand",
            "command:length",
        )
    resolved_mode = parse_mode(mode)
    verdicts = explain(
        command,
        cwd=cwd,
        project_root=project_root,
        home=home,
        write_root=write_root,
        extra_deny=extra_deny,
        extra_confirm=extra_confirm,
        session_start=session_start,
        tilde_home=tilde_home,
        chat_id=chat_id,
        mode=mode,
    )
    denies = [v for v in verdicts if v.tier is Tier.DENY]
    if denies:
        return Verdict(Tier.DENY, denies[0].reason, denies[0].rule)

    confirms = [v for v in verdicts if v.tier is Tier.CONFIRM]
    if confirms:
        if resolved_mode in (Mode.BYPASS, Mode.BYPASS_SUDO):
            return Verdict(Tier.ALLOW)
        if resolved_mode is Mode.ACCEPT_EDITS:
            confirms = [v for v in confirms if v.rule not in ACCEPT_EDITS_RULES]
            if not confirms:
                return Verdict(Tier.ALLOW)
        if not ask_before_risky:
            return Verdict(
                Tier.DENY,
                f"{confirms[0].reason} — blocked because tools.shell.ask_before_risky is off",
                confirms[0].rule,
            )
        return Verdict(Tier.CONFIRM, confirms[0].reason, confirms[0].rule)

    return Verdict(Tier.ALLOW)


def describe_policy() -> str:
    """One-line summary of the active policy, for /doctor and the README."""
    return (
        f"{len(DENY_RULES)} hard-deny rules, {len(CONFIRM_RULES)} confirm rules, "
        f"{len(SYSTEM_PREFIXES)} protected system prefixes, "
        f"{len(PROTECTED_SUBPATHS)} protected subpaths, "
        f"{len(APPROVAL_SUBPATHS)} approval subpaths, "
        f"{len(SECRET_FILE_BASENAMES)} secret files refused on read, "
        f"{len(PIPE_TARGETS)} pipe targets blocked"
    )


__all__ = [
    "Tier",
    "Verdict",
    "Mode",
    "MODES",
    "parse_mode",
    "ACCEPT_EDITS_RULES",
    "PRIVILEGE_RULES",
    "classify",
    "explain",
    "tokenize",
    "describe_policy",
    "protected_write",
    "protected_read",
    "read_guard",
    "SECRET_FILE_BASENAMES",
    "referenced_paths",
    "quoted_paths",
    "effective_cwd",
    "DENY_RULES",
    "CONFIRM_RULES",
    "SYSTEM_PREFIXES",
    "READ_ONLY_COMMANDS",
    "READ_ONLY_UNLESS",
    "PIPE_TARGETS",
    "PROTECTED_SUBPATHS",
    "APPROVAL_SUBPATHS",
    "COMMAND_LENGTH_CAP",
]
