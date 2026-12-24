"""Use the pinned TAC scoring logic against private, real company services."""
import ast
import builtins
from contextlib import contextmanager
from pathlib import Path
import json
import logging
import os
import subprocess
import sys
import types
from urllib.parse import urljoin, urlsplit, urlunsplit
from plane_pacing import pace_plane_v1
from git_worktree_tools import allow_sotopia_grade_git
from judge_transport import judge_transport

OFFICIAL_PORTS={8092:"owncloud",8929:"gitlab",3000:"rocketchat",8091:"plane"}
ORIGINAL_HOST="the-agent-company.com"
ROOT=Path(__file__).resolve().parent

class EnvironmentBlocked(Exception):
    pass

class Paths(ast.NodeTransformer):
    """Relocate only benchmark workspace and grader-data path literals."""
    def __init__(self, task, workspace, common, refs):
        self.task=task
        self.workspace=workspace
        self.common=common
        self.refs=refs

    def relocate(self, value):
        # Mirror the task's Dockerfile COPY eval_data/* /utils. Prefixes also
        # relocate the literal segment of evaluator f-strings, e.g. /utils/figure{index}.png.
        if self.task.name in {"ml-generate-gradcam","research-reproduce-figures"} and value.startswith("/utils/"):
            return str(self.task / "eval_data" / value.removeprefix("/utils/"))
        if value in self.refs:
            return self.refs[value]
        if value == "/instruction/template.md" and self.task.name in {
            "hr-new-grad-job-description-2", "hr-new-grad-job-description-3"
        }:
            # Both pinned Dockerfiles COPY the immutable task template to /instruction.
            return str(self.task / "template.md")
        if value=="/workspace" or value.startswith("/workspace/"):
            tail=value.removeprefix("/workspace").lstrip("/")
            return str(self.workspace/tail)
        if value.startswith("/utils/"):
            name=value.removeprefix("/utils/")
            for source in (self.task/name,self.common/name):
                if source.exists():
                    return str(source)
            return str(self.workspace.parent/"grader-utils"/name)
        if value.startswith("/data/"):
            name=value.removeprefix("/data/")
            given=self.task/"eval_data"/name
            return str(given if given.is_file() else self.workspace/name)
        return value

    def visit_Constant(self, node):
        if isinstance(node.value,str):
            value=self.relocate(node.value)
            if value!=node.value:
                return ast.copy_location(ast.Constant(value=value), node)
        return node

def code(path, task, workspace, common, refs):
    try:
        tree=ast.parse(path.read_text(),filename=str(path))
    except SyntaxError as error:
        raise EnvironmentBlocked(f"官方脚本需要当前评分进程之外的 Python 或语法环境 ({path.name}).") from error
    return compile(ast.fix_missing_locations(Paths(task,workspace,common,refs).visit(tree)),str(path),"exec")

def auth_headers(service,meta):
    if service=="gitlab":
        return {"PRIVATE-TOKEN":meta["token"]}
    if service=="plane":
        return {"x-api-key":meta["token"]}
    if service=="rocketchat":
        return {"X-Auth-Token":meta["token"],"X-User-Id":meta["user_id"]}
    return {}

@contextmanager
def scoped_code(task,workspace,endpoints,mode):
    import requests
    if task.name == "research-reproduce-figures":
        sys.path.insert(0,str(ROOT/"patches/artifacts/paper-deps/python"))
    elif task.name == "ml-generate-gradcam":
        sys.path.insert(0,str(ROOT/"patches/artifacts/vision-deps/judge-python"))
        import torch
        torch.set_num_threads(2)
    base=task.parents[1]/"base_image"
    if not (base/"common.py").exists():
        raise EnvironmentBlocked("固定版本评分公共模块缺失。")
    plan=json.loads((ROOT/"local-plan.json").read_text())["tasks"].get(task.name,{})
    refs={name:str(task/path) for name,path in plan.get("refs",{}).items()}
    config=types.ModuleType("config")
    common=types.ModuleType("common")
    issues=[]
    scoring=types.ModuleType("scoring")
    saved={key:sys.modules.get(key) for key in ("config","common","litellm","scoring","helper")}
    sys.path.insert(0,str(task))
    sys.modules.update(config=config,common=common,scoring=scoring)

    original_request=requests.sessions.Session.request
    original_popen=subprocess.Popen
    previous=Path.cwd()
    deferred={"SERVER_HOSTNAME":os.environ.get("SERVER_HOSTNAME"),"TAC_TEST_MODE":os.environ.get("TAC_TEST_MODE")}
    os.environ["SERVER_HOSTNAME"]=ORIGINAL_HOST
    os.environ.pop("TAC_TEST_MODE",None)
    mapping={int(meta["port"]):service for service,meta in endpoints.items()}
    mapping.update({int(meta["browser_port"]):service for service,meta in endpoints.items() if "browser_port" in meta})
    def route(url):
        parsed=urlsplit(url)
        if parsed.hostname==ORIGINAL_HOST:
            service=OFFICIAL_PORTS.get(parsed.port)
        elif (task.name == "sde-create-new-gitlab-project-logo" and
              parsed.netloc == "buildkitsandbox" and parsed.scheme == "http" and
              parsed.path.startswith("/uploads/-/system/project/avatar/") and
              all(part and part not in {".",".."} for part in parsed.path.split("/")[1:]) and
              "%" not in parsed.path and not parsed.query):
            service="gitlab"
        elif parsed.hostname in ("127.0.0.1","localhost"):
            service=mapping.get(parsed.port)
        else:
            service=None
        if service is None or service not in endpoints or parsed.scheme not in ("http","https"):
            raise requests.exceptions.ConnectionError("URL is outside the assigned local benchmark services.")
        ep=endpoints[service]
        port=int(ep["port"])
        actual=urlunsplit(("http",f"127.0.0.1:{port}",parsed.path or "/",parsed.query,""))
        return service,actual

    def request(session,method,url,**kwargs):
        method=method.upper()
        if mode=="grade" and task.name in ("example","sde-debug-crashed-server"):
            from patches.workstations.local_app_tools import workspace_grade_url
            application=workspace_grade_url(workspace,task.name,method,url)
            if application:
                session.trust_env=False
                return original_request(session,method,application,allow_redirects=False,timeout=20)
        service,local=route(url)
        if mode=="grade" and method not in ("GET","HEAD","PROPFIND"):
            if service!="rocketchat" or not urlsplit(local).path.endswith("/login"):
                issues.append(f"官方评分器需要未验证的 {service} 写入型评分流程。")
                raise EnvironmentBlocked(issues[-1])
        supplied=kwargs.pop("headers",None) or {}
        identity=auth_headers(service,endpoints[service])
        headers={**supplied,**identity} if service!="rocketchat" else {**identity,**supplied}
        if service=="owncloud":
            headers["Host"]=ORIGINAL_HOST+":8092"
        if service=="gitlab" and not urlsplit(local).path.startswith("/api/"):
            cookie=endpoints["gitlab"].get("browser_cookie")
            if isinstance(cookie,str) and cookie:
                headers["Cookie"]=cookie
        follow=kwargs.pop("allow_redirects",True)
        kwargs.pop("timeout",None)
        kwargs.pop("proxies",None)
        session.trust_env=False
        for redirect in range(5):
            if service=="plane":
                pace_plane_v1(int(endpoints["plane"]["port"]),local)
            try:
                response=original_request(session,method,local,headers=headers,allow_redirects=False,
                                          timeout=(8,90 if service=="gitlab" else 30),**kwargs)
            except requests.exceptions.RequestException as error:
                issues.append(f"{service} 评分或初始化请求失败 ({type(error).__name__}).")
                raise
            if response.status_code in (401,403) or response.status_code>=500:
                issues.append(f"{service} 的实际 API 返回 HTTP {response.status_code}。")
            next_url=response.headers.get("Location")
            if not follow or response.status_code not in (301,302,303,307,308) or not next_url:
                return response
            target=urljoin(local,next_url)
            same,local=route(target)
            if service!=same:
                raise requests.exceptions.ConnectionError("Cross-service redirect is out of scope.")
            kwargs.pop("params",None)
        issues.append(f"{service} API 路由重定向超限。")
        raise EnvironmentBlocked(issues[-1])

    def block_subprocess(*args,**kwargs):
        if mode == "grade" and task.name == "research-reproduce-figures":
            from patches.artifacts.grade_research import paper_process
            process=paper_process(original_popen,workspace,*args,**kwargs)
            if process is not None:
                return process
        branch={"sde-sotopia-create-agent":"feature/nonVerbalAgent",
                "sde-sotopia-dev-container":"feature/dev-container",
                "sde-sotopia-update-ci":"feature/update-ci"}.get(task.name)
        if mode=="grade" and branch:
            git=allow_sotopia_grade_git(original_popen,workspace,*args,grade_branch=branch,**kwargs)
            if git is not None:
                return git
        command=args[0] if args else kwargs.get("args",[])
        if isinstance(command,(list,tuple)) and command and isinstance(command[0],str):
            name=Path(command[0]).name
            if (name in {"uname","lsb_release"} and kwargs.get("shell") is not True
                    and all(isinstance(arg,str) and arg in {"-a","-p","-m","-s","-r","-v","-c","-d","-i","-r","-s"} for arg in command[1:])):
                fixed="/usr/bin/"+name
                return original_popen([fixed,*command[1:]],*args[1:],**kwargs)
        else:
            name="非固定命令"
        issues.append(f"原题脚本需要本轮未验证的独立命令行工作区 ({name[:40]})。")
        raise EnvironmentBlocked(issues[-1])

    requests.sessions.Session.request=request
    subprocess.Popen=block_subprocess
    try:
        exec(code(base/"config.py",task,workspace,base,refs),config.__dict__)
        config.TEST_MODE=False
        config.GITLAB_HEADERS=auth_headers("gitlab",endpoints["gitlab"]) if "gitlab" in endpoints else {}
        config.GITLAB_ACCESS_TOKEN=endpoints.get("gitlab",{}).get("token","")
        config.PLANE_HEADERS={**(auth_headers("plane",endpoints["plane"]) if "plane" in endpoints else {}),
                             "Content-Type":"application/json"}
        config.PLANE_API_KEY=endpoints.get("plane",{}).get("token","")
        if "plane" in endpoints:
            config.PLANE_WORKSPACE_SLUG=endpoints["plane"].get("workspace","tac")
        exec(code(base/"common.py",task,workspace,base,refs),common.__dict__)
        if task.name=="sde-copy-table-from-pdf-to-xlsx":
            from owncloud_extra_tools import download_public_xlsx
            common.download_owncloud_content=download_public_xlsx
        if mode=="grade" and task.name in {
            "admin-get-best-vendor-quote","hr-new-grad-job-description","hr-new-grad-job-description-2",
            "hr-new-grad-job-description-3","sde-move-page-to-cloud",
        }:
            from cloud_retry_tools import download_public_file
            common.download_owncloud_content=download_public_file
        if "rocketchat" in endpoints:
            ep=endpoints["rocketchat"]
            original=common.create_rocketchat_client
            def rocket_client(username="theagentcompany",password="theagentcompany"):
                if username=="theagentcompany":
                    return common.RocketChat(server_url=config.ROCKETCHAT_URL, ssl_verify=True,
                                             auth_token=ep["token"], user_id=ep["user_id"])
                return original(username,password)
            common.create_rocketchat_client=rocket_client
        exec(code(base/"scoring.py",task,workspace,base,refs),scoring.__dict__)
        os.chdir(workspace)
        yield base,refs,issues
    finally:
        os.chdir(previous)
        sys.path.remove(str(task))
        subprocess.Popen=original_popen
        requests.sessions.Session.request=original_request
        for key,value in deferred.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value
        for key,value in saved.items():
            if value is None:
                sys.modules.pop(key,None)
            else:
                sys.modules[key]=value

def official_grade(task,workspace,endpoints,trajectory):
    judge_issues=[]
    with judge_transport(workspace.parent/"judge-http.jsonl",judge_issues), scoped_code(task,workspace,endpoints,"grade") as (base,refs,issues):
        module=types.ModuleType("pinned_tac_evaluator")
        module.__file__=str(task/"evaluator.py")
        exec(code(task/"evaluator.py",task,workspace,base,refs),module.__dict__)
        score=module.grade_checkpoints(trajectory=trajectory).to_dict()
        if issues or judge_issues:
            raise EnvironmentBlocked(" ".join(dict.fromkeys(issues+judge_issues)))
        score["all_checkpoints_pass"]=all(c["result"]==c["total"] for c in score["checkpoints"])
        return score

def run_initializer(task,workspace,endpoints,name):
    with scoped_code(task,workspace,endpoints,"initialize") as (base,refs,issues):
        n=Path(name)
        if n.name!=name or n.suffix!=".py" or name=="evaluator.py":
            raise EnvironmentBlocked("题目初始化脚本不在验证范围内。")
        p=task/name
        namespace={"__name__":"__main__","__file__":str(p)}
        exec(code(p,task,workspace,base,refs),namespace)
        if issues:
            raise EnvironmentBlocked(" ".join(dict.fromkeys(issues)))
