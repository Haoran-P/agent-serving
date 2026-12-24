#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(cat temporary-path.txt)
case "$work" in /tmp/tac-qwen-owncloud.turn30.*) ;; *) exit 2 ;; esac
root="$work/bundle/rootfs"
test -s image-provenance.json
test -f "$root/var/www/html/config/config.php"
cloud=
entropy=
cleanup() {
    code=$?
    trap - EXIT
    set +e
    for pid in "$cloud" "$entropy"; do
        if [[ -n "$pid" ]]; then
            kill -TERM "$pid" 2>/dev/null
            wait "$pid" 2>/dev/null
        fi
    done
    for log in "$root"/var/log/apache2/{error,access}.tac-native.log; do
        if test -f "$log"; then cp "$log" "$(basename "$log")"; fi
    done
    printf '%s\n' "$code" >owncloud-exit-code
    exit "$code"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
python3 -B - "$root" <<'PY'
from pathlib import Path
import os,socket,stat,sys
root=Path(sys.argv[1])
for port in (18192,):
 with socket.socket() as probe:
    probe.bind(("127.0.0.1",port))
ports=root/"etc/apache2/ports.conf"
assert ports.is_file() and not ports.is_symlink()
ports.write_text("Listen 127.0.0.1:18192\n")
site=root/"etc/apache2/sites-available/000-default.conf"
s=site.read_text()
if "<VirtualHost *:80>" in s:
    s=s.replace("<VirtualHost *:80>","<VirtualHost 127.0.0.1:18192>")
s=s.replace("/error.log","/error.tac-native.log").replace("/access.log","/access.tac-native.log")
site.write_text(s)
apache=root/"etc/apache2/apache2.conf"
source=apache.read_text()
if "/error.tac-native.log" not in source:
    apache.write_text(source.replace("/error.log","/error.tac-native.log")+"\nServerName localhost\n")
# The foreground wrapper redirects diagnostic output here. Keep it inside
# the disposable filesystem and use the kernel RNG through getrandom().
null=root/"dev/null"
null.touch(exist_ok=True)
null.chmod(0o666)
rng=root/"dev/urandom"
if not rng.exists():
    os.mkfifo(rng,0o444)
assert stat.S_ISFIFO(rng.lstat().st_mode)
PY

python3 -B ./feed-entropy.py "$root/dev/urandom" >entropy.log 2>&1 &
entropy=$!
printf '%s\n' "$entropy" >entropy.pid

setsid env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin     LANG=C.UTF-8 /usr/sbin/chroot "$root" /bin/bash -c     'cd /var/www/html; exec /usr/local/bin/docker-entrypoint.sh /usr/local/bin/apache2-foreground' >apache-launch.log 2>&1 &
cloud=$!
printf '%s\n' "$cloud" >owncloud.pid
started=$SECONDS
until curl --noproxy '*' -fsS --max-time 15 -H 'Host: the-agent-company.com:8092' http://127.0.0.1:18192/status.php -o status.json 2>>startup-health.log; do
    if ! kill -0 "$cloud" 2>/dev/null || (( SECONDS - started > 90 )); then
        echo "Native Apache/ownCloud did not reach status.php."
        exit 1
    fi
    sleep 2
done
printf '%s\n' "$$" >owncloud-controller.pid
wait "$cloud"
