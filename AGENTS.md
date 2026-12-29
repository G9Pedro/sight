# Waiting for Sight builds and benchmarks

Keep a long Cargo build or benchmark in the foreground of its shell or SSH
session. If the tool yields a running session, resume that session with a
bounded wait that returns on completion. Do independent work while it runs.
Avoid fixed sleeps before checking a log. A quiet log cannot establish success.

When a Bash script needs to do other work before collecting its own child,
capture the PID immediately and wait in the same shell. For example, from
the checkout on the build host:

```bash
log=$(mktemp) || exit 1
cargo test --locked --test cli_contract >"$log" 2>&1 &
job=$!
# Independent work can run here.
status=0
wait "$job" || status=$?
tail -n 30 "$log"
printf 'Complete log at %s\n' "$log"
exit "$status"
```

Keep existing deadlines and resource locks. For an already detached job,
use the launcher's completion notification or its recorded exit status.
A new SSH session cannot use Bash wait on a child of the previous shell.
Keep sleeps that are part of the experimental protocol or retry backoff.
