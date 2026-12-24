"""Loopback-only process supervisor for TAC's original Plane images and backup."""
from datetime import datetime, timezone
from http.client import HTTPConnection
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import secrets
import shutil
import signal
from socket import create_connection, socket, SOL_SOCKET, SO_REUSEADDR
import subprocess
import tarfile
import time
import traceback
from urllib.parse import quote

OUT = Path(__file__).resolve().parent
TEMP = Path((OUT/"temporary-path.txt").read_text().strip())
assert TEMP.parent == Path("/tmp") and TEMP.name.startswith("standalone-plane.tac-five.")
EXACT = TEMP/"exact"
RESET_TEMPLATE = "tac_plane_initial_snapshot"
SOURCE_TREE = Path("/tmp/tac-smoke.cLUdTb/TheAgentCompany-98b68ef82a47690c316f42fddb05baafaab56851")
PORTS = {"api":18881, "proxy":18880, "web":18882, "admin":18883, "space":18884, "db":15433, "cache":16381}
PROJECT_ID = "39ccbb74-8f1d-4259-8f75-df9ffbc9a962"
WORKSPACE = "tac"
API = "/api/v1"
REPORT = {"release": "TheAgentCompany servers-plane 1.0.0 (TAC fork)", "mode":"exact_image_and_seed_with_local_chroot_supervision",
          "ports": PORTS, "events": [], "snapshot": "plane-20241031-0351"}
PIDS = {}
STATE = "preflight"
STOP = False

def clock():
    return datetime.now(timezone.utc).isoformat()

def event(name, value):
    REPORT["events"].append({"event":name,"value":value,"time":clock()})
    print(json.dumps(REPORT["events"][-1],ensure_ascii=False),flush=True)

def root(key):
    return EXACT/key/"rootfs"

def write(path,text,mode=0o644):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink(): path.unlink()
    path.write_text(text)
    path.chmod(mode)
    return path

def envfile(path):
    env={}
    for line in path.read_text().splitlines():
        if re.match(r"^[A-Z][A-Z0-9_]*=",line):
            key,value=line.split("=",1)
            value=value.strip()
            env[key]=value[1:-1] if len(value)>1 and value[0]==value[-1] and value[0] in ('"',"'") else value
    return env

def child(key, name, args, *, user="65534:65534", cwd="/", extra=None, hold=True):
    candidates=(OUT/"tac-original-core-image-provenance.json",OUT/"tac-original-image-provenance.json")
    declared=next(entry[key]["config"] for file in candidates if file.is_file()
                  for entry in (json.loads(file.read_text()),) if key in entry)
    env = dict(row.split("=",1) for row in declared.get("Env",[]) if "=" in row)
    env.update({"HOME":"/tmp","LANG":"C.UTF-8","TERM":"dumb","OMP_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
                "NODE_ENV":"production","HTTP_PROXY":"http://127.0.0.1:1","HTTPS_PROXY":"http://127.0.0.1:1",
                "NO_PROXY":"localhost,127.0.0.1","AWS_EC2_METADATA_DISABLED":"true","OTEL_SDK_DISABLED":"true"})
    env.update(extra or {})
    log=OUT/("tac-"+name+".log")
    with log.open("wb") as fd:
        proc=subprocess.Popen(["/usr/sbin/chroot","--userspec="+user,str(root(key)),"/bin/sh","-c",
                               'cd "$1"; shift; umask 027; exec "$@"',"tac-plane",cwd,*args],
                              env=env,stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT,start_new_session=True)
    PIDS[name]=proc
    if hold:
        return proc
    code=proc.wait(timeout=80)
    if code:
        raise RuntimeError(f"{name} exited {code}; see {log.name}")
    return log.read_text(errors="replace")

def wait(name,fn,proc=None,seconds=50):
    limit=time.monotonic()+seconds
    while not STOP and time.monotonic()<limit:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited {proc.returncode}")
        try:
            result=fn()
        except (OSError, ValueError):
            result=None
        if result:
            return result
        time.sleep(.30)
    raise RuntimeError(f"{name} readiness timeout")

def member_path(member):
    path=PurePosixPath(member.name)
    if path.is_absolute() or any(part==".." for part in path.parts):
        raise RuntimeError("Invalid benchmark backup path")
    if not (member.isdir() or member.isfile()):
        raise RuntimeError("Unexpected backup member type: "+str(path))
    return path

def restore(key,name,target,uid,gid,marker):
    destination=root(key)/target
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/marker).exists():
        return destination
    seed=EXACT/name
    with tarfile.open(seed,"r:gz") as archive:
        entries=archive.getmembers()
        if sum(item.size for item in entries)>512*1024**2:
            raise RuntimeError("Seed exceeds expected isolated volume size")
        paths=[member_path(item) for item in entries]
        candidates=[path.parent for path in paths if path.name==marker]
        anchor=min(candidates,key=lambda path:len(path.parts),default=None)
        if anchor is None:
            raise RuntimeError(f"{name} missing required marker")
        for member,path in zip(entries,paths):
            if not path.is_relative_to(anchor):
                continue
            dest=destination/path.relative_to(anchor)
            if member.isdir():
                dest.mkdir(parents=True,exist_ok=True)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as r,dest.open("xb") as w:
                    shutil.copyfileobj(r,w)
            if dest!=destination:
                dest.chmod(member.mode & 0o777)
                os.chown(dest,uid,gid)
    destination.chmod(0o700)
    os.chown(destination,uid,gid)
    return destination

def open_socket(port):
    with create_connection(("127.0.0.1",port),timeout=2):
        return True

def http(path, *, token="", port=None):
    conn=HTTPConnection("127.0.0.1",port or PORTS["api"],timeout=5)
    try:
        headers={"Accept":"application/json"}
        if token:
            headers["X-API-Key"]=token
        conn.request("GET",path,headers=headers)
        result=conn.getresponse()
        return result.status, result.read(4*1024**2), result.getheader("Location")
    finally:
        conn.close()

def items(body):
    obj=json.loads(body)
    if isinstance(obj,list):
        return obj
    vals=obj.get("results",obj.get("data",[]))
    return vals if isinstance(vals,list) else []

def api_check(token):
    url=f"{API}/workspaces/{WORKSPACE}/projects/"
    code,body,_=http(url,token=token)
    if code!=200:
        raise RuntimeError(f"Original benchmark API credentials returned project lookup HTTP {code}")
    project=next((item for item in items(body) if item.get("id")==PROJECT_ID),None)
    if not project or project.get("name")!="Frontend Development":
        raise RuntimeError("Original benchmark project UUID or name did not match.")
    project_base=f"{url}{PROJECT_ID}"
    for noun in ("issues","work-items"):
        code,body,_=http(f"{project_base}/{noun}/",token=token)
        if code==200:
            event("original_projects_api",{"status":200,"project_id":PROJECT_ID,
                                         "project_name":project["name"],"project_path":url})
            event("original_issue_baseline",{"status":200,"items_on_first_page":len(items(body)),
                "target_issue_present":any(q.get("name","").strip().casefold()=="improve page loading speed" for q in items(body))})
            return noun
    raise RuntimeError("Neither official issue route returned HTTP 200.")

def startup():
    global STATE
    for key in ("backend","db","cache"):
        fs=root(key)
        assert (fs/"etc").is_dir(),key
    for key in ("backend","db","cache","web","space","admin","proxy"):
        fs=root(key)
        if not (fs/"etc").is_dir(): continue
        write(fs/"etc/hosts","127.0.0.1 localhost\n::1 localhost\n")
        write(fs/"etc/resolv.conf","nameserver 127.0.0.1\noptions attempts:1 timeout:1\n")
        write(fs/"dev/null","",0o666)
        (fs/"tmp").mkdir(exist_ok=True)
        (fs/"tmp").chmod(0o1777)
    for port in (PORTS[key] for key in ("api", "db", "cache")):
        with socket() as test:
            test.setsockopt(SOL_SOCKET,SO_REUSEADDR,1)
            test.bind(("127.0.0.1",port))
    original=envfile(TEMP/"tac-plane-original.env")
    STATE="restore-original-database"
    pgdata=restore("db","pgdata.tar.gz","var/lib/postgresql/data",70,70,"PG_VERSION")
    event("original_postgres_seed",{"pg_major":(pgdata/"PG_VERSION").read_text().strip(),"snapshot":REPORT["snapshot"]})
    # The official backup may contain a persisted PID. This copy is disposable.
    (pgdata/"postmaster.pid").unlink(missing_ok=True)
    pg=child("db","postgres",["postgres","-D","/var/lib/postgresql/data","-h","127.0.0.1",
                              "-p",str(PORTS["db"]),"-k","/tmp","-c","dynamic_shared_memory_type=mmap",
                              "-c","max_connections=50"],user="70:70")
    def postgres_ready():
        probe=subprocess.run(["/usr/sbin/chroot","--userspec=70:70",str(root("db")),"/usr/local/bin/pg_isready",
                              "-h","127.0.0.1","-p",str(PORTS["db"]),"-t","1"],
                             stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=3)
        return probe.returncode==0
    wait("original PostgreSQL",postgres_ready,pg)
    pg_env={"PGHOST":"127.0.0.1","PGPORT":str(PORTS["db"]),"PGUSER":original["POSTGRES_USER"],
            "PGPASSWORD":original["POSTGRES_PASSWORD"]}
    verified=child("db","postgres-select",["psql","-d",original["POSTGRES_DB"],"-Atqc",
                  "SELECT count(*) FROM projects WHERE id = '39ccbb74-8f1d-4259-8f75-df9ffbc9a962';"],
                  user="70:70",extra=pg_env,hold=False).strip()
    if verified!="1":
        raise RuntimeError("Original Frontend Development project was not restored")
    event("database_project_present",True)
    database = original["POSTGRES_DB"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", database):
        raise RuntimeError("Unexpected original PostgreSQL database identifier.")
    temporary_db_sql(pg_env, "postgres-template-drop",
                     f'DROP DATABASE IF EXISTS "{RESET_TEMPLATE}" WITH (FORCE)')
    temporary_db_sql(pg_env, "postgres-template",
                     f'CREATE DATABASE "{RESET_TEMPLATE}" TEMPLATE "{database}"')
    event("private_database_reset_template_ready", True)
    STATE="restore-original-cache"
    restore("cache","redisdata.tar.gz","data",999,1000,"dump.rdb")
    start_cache()
    STATE="start-original-django-api"
    pgurl=f"postgresql://{quote(original['POSTGRES_USER'],safe='')}:{quote(original['POSTGRES_PASSWORD'],safe='')}@127.0.0.1:{PORTS['db']}/{original['POSTGRES_DB']}"
    url=f"http://127.0.0.1:{PORTS['proxy']}"
    extras={**original,"DATABASE_URL":pgurl,"PGHOST":"127.0.0.1","POSTGRES_PORT":str(PORTS["db"]),
            "REDIS_URL":f"redis://127.0.0.1:{PORTS['cache']}/","REDIS_HOST":"127.0.0.1","REDIS_PORT":str(PORTS["cache"]),
            "SECRET_KEY":secrets.token_hex(32),"DEBUG":"0","SENTRY_DSN":"","WEB_URL":url,"CORS_ALLOWED_ORIGINS":url,
            "ALLOWED_HOSTS":"127.0.0.1,localhost,the-agent-company.com","GUNICORN_WORKERS":"1"}
    start_api(extras)
    token=runpy.run_path(str(SOURCE_TREE/"workspaces/base_image/config.py"))["PLANE_API_KEY"]
    noun=api_check(token)
    state={"port":PORTS["api"],"token":token,"workspace":WORKSPACE,"project_id":PROJECT_ID,
           "base_path":API,"work_items_path":noun,"fixture":"official TAC plane-20241031-0351 PG/Valkey backup",
           "version":"official TAC servers-plane-backend:1.0.0"}
    fd=os.open(TEMP/"plane-interface.json",os.O_CREAT|os.O_WRONLY|os.O_TRUNC,0o600)
    with os.fdopen(fd,"w") as stream:
        json.dump(state,stream,ensure_ascii=False,indent=2)
    event("authenticated_api_ready",{"port":PORTS["api"],"issue_route":noun,"original_fixture":True})
    return extras, pg_env, token

def temporary_db_sql(pg_env, label, command):
    child("db", label, ["psql", "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-Atqc", command],
          user="70:70", extra=pg_env, hold=False)

def start_cache():
    kv=child("cache","valkey",["valkey-server","--bind","127.0.0.1","--port",str(PORTS["cache"]),
                           "--save","","--appendonly","no","--dir","/data","--loglevel","notice"],user="999:1000")
    wait("original Valkey",lambda:open_socket(PORTS["cache"]),kv)
    event("valkey_ready",True)

def start_api(extras):
    fs=root("backend")
    (fs/"code/plane/logs").mkdir(parents=True,exist_ok=True)
    os.chown(fs/"code/plane/logs",65534,65534)
    worker="uvicorn.workers.UvicornWorker"
    if not (fs/"code/plane/asgi.py").exists():
        worker="sync"
    target="plane.asgi:application" if worker!="sync" else "plane.wsgi:application"
    api=child("backend","api",["gunicorn","-w","1","-k",worker,target,"-b",f"127.0.0.1:{PORTS['api']}",
                            "--access-logfile","-"],cwd="/code",extra=extras)
    wait("original Plane API",lambda:open_socket(PORTS["api"]),api,80)

def stop_component(name):
    proc = PIDS[name]
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=4)

def reset_fixture(extras, pg_env, token):
    reset_request = TEMP/"reset-plane.request"
    ticket = reset_request.read_text().strip()
    reset_request.unlink()
    response = TEMP/"reset-plane.response"
    try:
        stop_component("api")
        stop_component("valkey")
        database = extras["POSTGRES_DB"]
        temporary_db_sql(pg_env, "postgres-reset-drop", f'DROP DATABASE "{database}" WITH (FORCE)')
        temporary_db_sql(pg_env, "postgres-reset-clone", f'CREATE DATABASE "{database}" TEMPLATE "{RESET_TEMPLATE}"')
        start_cache()
        start_api(extras)
        api_check(token)
        event("original_snapshot_reset", {"ticket": ticket})
        write(response, json.dumps({"ticket": ticket, "status": "ready"}), 0o600)
    except Exception as error:
        write(response, json.dumps({"ticket": ticket, "status": "failed", "error": str(error)}), 0o600)
        raise

def shutdown():
    for proc in reversed(tuple(PIDS.values())):
        if proc.poll() is None:
            try: os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError: pass
    limit=time.monotonic()+12
    for proc in reversed(tuple(PIDS.values())):
        try: proc.wait(timeout=max(.1,limit-time.monotonic()))
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=4)
    REPORT["cleanup_processes"]={name:proc.returncode for name,proc in PIDS.items()}

def stop(_s,_f):
    global STOP
    STOP=True

def main():
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    write(OUT/"controller.pid",str(os.getpid())+"\n")
    result=0
    try:
        extras, pg_env, token = startup()
        REPORT["status"]="ready"
        write(OUT/"tac-exact-report.json",json.dumps(REPORT,indent=2)+"\n")
        while not STOP:
            for name in ("api","postgres","valkey"):
                if PIDS[name].poll() is not None:
                    raise RuntimeError(f"{name} stopped during hold")
            if (TEMP/"stop-plane").exists():
                break
            if (TEMP/"reset-plane.request").exists():
                reset_fixture(extras, pg_env, token)
                write(OUT/"tac-exact-report.json", json.dumps(REPORT, indent=2) + "\n")
            time.sleep(.35)
    except Exception as error:
        REPORT.update(status="failed",final_stage=STATE,error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        result=1
    finally:
        (TEMP/"plane-interface.json").unlink(missing_ok=True)
        shutdown()
        REPORT["finished_at_utc"]=clock()
        write(OUT/"tac-exact-report.json",json.dumps(REPORT,indent=2)+"\n")
    return result

if __name__=="__main__":
    raise SystemExit(main())
