"""Typed operations on real, private benchmark application instances."""
import hashlib
import html
import json
import re
from urllib.parse import quote, urlencode, urlsplit

from file_tools import _tool, _field
from runtime import record, request

URL = _field("string", "Relative page path or the company URL printed in the task.")
TEXT = _field("string", "Text supplied by the user.")
ID = _field("integer", "Record identifier from a listing.")
KEY = _field("string", "Identifier from a listing.")
SEARCH = _field("string", "Optional search substring.")
CANONICAL_PORTS = {"gitlab":8929,"rocketchat":3000,"plane":8091}
API_PREFIX = {"gitlab":"/api/v4","rocketchat":"/api/v1","plane":"/api/v1"}
OPEN = _tool("open_browser_page",
             "Request a page from this local company service and report its HTTP result. "
             "List records first if a path requires a record identifier.",
             {"url":URL},["url"])

SPECS = {
    "gitlab":[
        _tool("get_project","Read project metadata and available page links.",{},[]),
        _tool("list_milestones","List project milestones and their state.",{"search":SEARCH},[]),
        _tool("create_milestone","Create a milestone in the task project.",{"title":TEXT},["title"]),
        _tool("set_milestone_state","Close or activate a milestone.",
              {"milestone_id":ID,"state":{"type":"string","enum":["close","activate"]}},["milestone_id","state"]),
        _tool("list_issues","List issues in the task project. Issue IID is project-local.",
              {"search":SEARCH},[]),
        _tool("set_issue_milestone","Set the milestone of a GitLab project issue.",
              {"issue_iid":ID,"milestone_id":ID},["issue_iid","milestone_id"]),
    ],
    "rocketchat":[
        _tool("list_channels","List available public channels.",{},[]),
        _tool("get_channel","Get details and a page path for a channel by its name.",
              {"name":TEXT},["name"]),
        _tool("read_channel","Read recent messages from a channel by its name.",
              {"name":TEXT},["name"]),
        _tool("post_channel_message","Send a message with the supplied text to a local channel.",
              {"name":TEXT,"message":TEXT},["name","message"]),
    ],
    "plane":[
        _tool("list_projects","List workspace projects and their browser paths.",{},[]),
        _tool("list_work_items","List work items in a project.",
              {"project_id":KEY},["project_id"]),
        _tool("create_work_item","Create a work item in the selected project.",
              {"project_id":KEY,"title":TEXT,"description":TEXT},["project_id","title"]),
    ],
}

def picked(obj, fields):
    return {name:obj[name] for name in fields if name in obj}

def nonempty(value, maximum=300):
    if not isinstance(value,str) or not value.strip() or len(value)>maximum:
        raise ValueError("Invalid or excessively long input.")
    return value

def positive(value):
    if not isinstance(value,int) or isinstance(value,bool) or value<=0:
        raise ValueError("Expected a positive integer identifier.")
    return value

def rows(data):
    if isinstance(data,list):
        return data
    if isinstance(data,dict) and isinstance(data.get("results"),list):
        return data["results"]
    raise ValueError("The service returned an unexpected list format.")

def channel_name(name):
    clean=nonempty(name).removeprefix("#")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",clean):
        raise ValueError("Enter a public channel name.")
    return clean

def auth(service, ep):
    if service=="gitlab":
        return {"PRIVATE-TOKEN":ep["token"]}
    if service=="rocketchat":
        return {"X-Auth-Token":ep["token"],"X-User-Id":ep["user_id"]}
    return {"X-API-Key":ep["token"]}

class ServiceAPIError(ValueError):
    def __init__(self, service, status, message, response):
        super().__init__(f"{service} API returned HTTP {status}: {str(message)[:260]}")
        self.status = status
        self.error_type = response.get("errorType")
        details = response.get("details")
        self.auth_method = details.get("method") if isinstance(details, dict) else None


class ServiceTools:
    def __init__(self, service, endpoint, evidence):
        self.service=service
        self.endpoint=endpoint
        self.events=evidence
        self.accesses=[]
        self.navigated=[]
        self._det_msg_seq=0
        self.specifications=[OPEN,*SPECS[service]]
        self.origin=f"http://the-agent-company.com:{CANONICAL_PORTS[service]}"
        self.api=endpoint.get("base_path",API_PREFIX[service]).rstrip("/")
        self.headers=auth(service,endpoint)
        if service=="gitlab":
            self.project_path=endpoint.get("project_path","root/risingwave")
            self.project=f"/projects/{quote(self.project_path,safe='')}"
        elif service=="plane":
            self.workspace=endpoint["workspace"]
            self.project_id=endpoint["project_id"]
            self.projects=f"/workspaces/{quote(self.workspace,safe='')}/projects"

    def invoke(self,name,args):
        if name not in {spec["function"]["name"] for spec in self.specifications}:
            raise ValueError("Unknown tool for this service.")
        return getattr(self,name)(**args)

    def log(self, method, path, port, status):
        row={"service":self.service,"method":method,"path":path,"port":port,"status":status}
        self.accesses.append(row)
        record(self.events,"service_request",**row)

    def api_request(self,method,path,params=None,data=None,*,request_headers=None):
        endpoint=self.api+path+("?"+urlencode(params) if params else "")
        payload=json.dumps(data).encode() if data is not None else None
        port=int(self.endpoint["port"])
        headers={**self.headers,"Accept":"application/json","Content-Type":"application/json",**(request_headers or {})}
        timeout=90 if self.service=="gitlab" else 35
        status,response=request(port,method,endpoint,headers=headers,body=payload,timeout=timeout,max_bytes=3*1024**2)
        self.log(method,endpoint,port,status)
        try:
            decoded=json.loads(response)
        except ValueError:
            raise RuntimeError(f"{self.service} API returned HTTP {status} without a JSON response.")
        if status not in (200,201,202) or (isinstance(decoded,dict) and decoded.get("success") is False):
            message=decoded.get("message") or decoded.get("error") or decoded.get("detail") if isinstance(decoded,dict) else None
            raise ServiceAPIError(self.service, status, message, decoded if isinstance(decoded, dict) else {})
        return decoded

    def open_browser_page(self,url):
        if not isinstance(url,str) or len(url)>450:
            raise ValueError("Expected a page path.")
        target=urlsplit(url)
        if target.netloc and f"{target.scheme}://{target.netloc}"!=self.origin:
            raise ValueError("Use the current company-service host shown in the task.")
        path=target.path
        if not path.startswith("/") or "%" in path or "//" in path or ".." in path.split("/"):
            raise ValueError("Invalid browser path.")
        if self.service=="gitlab":
            allowed={"/",f"/{self.project_path}",f"/{self.project_path}/-/milestones",f"/{self.project_path}/-/issues"}
        elif self.service=="plane":
            project_prefix=f"/{self.workspace}/projects/{self.project_id}"
            allowed={"/",f"/{self.workspace}",f"/{self.workspace}/projects",project_prefix,project_prefix+"/issues"}
        else:
            allowed={"/","/home","/directory","/channel/general"}
        if (path.rstrip("/") or "/") not in allowed:
            raise ValueError("Page outside this task's workspace.")
        port=int(self.endpoint.get("browser_port",self.endpoint["port"]))
        timeout=55 if self.service=="gitlab" else 22
        status,body=request(port,"GET",path,headers={"Accept":"text/html"},timeout=timeout,max_bytes=3*1024**2)
        self.log("GET",path,port,status)
        absolute=self.origin+path
        if status==200:
            self.navigated.append(absolute)
        title=re.search(rb"<title(?:\s[^>]*)?>(.*?)</title>",body,re.I|re.S)
        return {"browser_url":absolute,"status":status,
                "page_title":html.unescape(title.group(1).decode(errors="replace"))[:160] if title else None}

    def get_project(self):
        result=self.api_request("GET",self.project)
        item=picked(result,("id","name","path_with_namespace","description"))
        item["pages"]={name:f"{self.origin}/{self.project_path}/-/{name}" for name in ("milestones","issues")}
        return item

    def list_milestones(self,search=None):
        args={"per_page":100}
        if search:
            args["search"]=nonempty(search)
        milestones=rows(self.api_request("GET",self.project+"/milestones",args))
        return [picked(item,("id","iid","title","state","description")) for item in milestones[:70]]

    def create_milestone(self,title):
        item=self.api_request("POST",self.project+"/milestones",data={"title":nonempty(title)})
        return picked(item,("id","iid","title","state"))

    def set_milestone_state(self,milestone_id,state):
        if state not in ("close","activate"):
            raise ValueError("State event must be close or activate.")
        item=self.api_request("PUT",f"{self.project}/milestones/{positive(milestone_id)}",data={"state_event":state})
        return picked(item,("id","iid","title","state"))

    def list_issues(self,search=None):
        args={"per_page":100}
        if search:
            args["search"]=nonempty(search)
        issues=rows(self.api_request("GET",self.project+"/issues",args))
        return [picked(item,("id","iid","title","state","milestone")) for item in issues[:70]]

    def set_issue_milestone(self,issue_iid,milestone_id):
        item=self.api_request("PUT",f"{self.project}/issues/{positive(issue_iid)}",
                              data={"milestone_id":positive(milestone_id)})
        return picked(item,("iid","title","milestone"))

    def list_channels(self):
        data=self.api_request("GET","/channels.list",{"count":80})
        return [picked(c,("_id","name","fname","topic")) for c in data.get("channels",[])[:80]]

    def get_channel(self,name):
        name=channel_name(name)
        data=self.api_request("GET","/channels.info",{"roomName":name})
        room=data["channel"]
        return {**picked(room,("_id","name","fname","topic")), "browser_url":self.origin+"/channel/"+room["name"]}

    def read_channel(self,name):
        room=self.get_channel(name)
        data=self.api_request("GET","/channels.history",{"roomId":room["_id"],"count":12})
        return [picked(msg,("_id","msg","ts","u")) for msg in data.get("messages",[])[:12]]

    def post_channel_message(self,name,message):
        name=channel_name(name)
        if name!="general":
            raise ValueError("Posting is scoped to the benchmark's general channel.")
        room=self.get_channel(name)
        text=nonempty(message,2500)
        self._det_msg_seq+=1
        det_id="tacs"+hashlib.sha256(f"tac-svc-msg:{self._det_msg_seq}:{room['_id']}:{text}".encode("utf-8")).hexdigest()[:20]
        data=self.api_request("POST","/chat.sendMessage",data={"message":{"_id":det_id,"rid":room["_id"],"msg":text}})
        return picked(data.get("message",{}),("_id","rid","msg","ts"))

    def list_projects(self):
        projects=rows(self.api_request("GET",self.projects+"/"))
        return [{**picked(p,("id","name","identifier","description")),
                 "issues_page":f"{self.origin}/{self.workspace}/projects/{p['id']}/issues/"} for p in projects[:80]]

    def work_items(self,project_id):
        if project_id!=self.project_id:
            raise ValueError("Select the project in this task.")
        section=self.endpoint.get("work_items_path","issues")
        if section not in ("issues","work-items"):
            raise ValueError("Invalid work-item API section.")
        return f"{self.projects}/{quote(project_id,safe='')}/{section}/"

    def list_work_items(self,project_id):
        return [picked(item,("id","name","sequence_id","state"))
                for item in rows(self.api_request("GET",self.work_items(project_id)))[:80]]

    def create_work_item(self,project_id,title,description=""):
        item=self.api_request("POST",self.work_items(project_id),data={
            "name":nonempty(title),"description_html":"<p>"+html.escape(description[:2000])+"</p>"})
        return picked(item,("id","name","sequence_id","state","project"))
