"""Task-local image creation, direct image attachment and GitLab avatar operations."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from time import sleep
from urllib.parse import quote
from uuid import uuid4

from artifact_tools import JUDGE_PATH, PYTHON
from file_tools import FileTools, FILENAME, _field, _tool
from runtime import request
from service_tools import nonempty


LAYER = {"type":"object","properties":{
    "shape":{"type":"string","enum":["rectangle","ellipse","polygon","text"]},
    "color":_field("string","Six-digit hex color, e.g. #117766."),
    "coordinates":{"type":"array","items":{"type":"integer"},"description":"0–255 canvas coordinates. Text uses a center x,y. Ellipses and rectangles use left,top,right,bottom. Polygons use x,y pairs."},
    "text":_field("string","Characters to draw for a text layer."),
    "font":{"type":"string","enum":["sans","mono","serif"]},
    "font_size":_field("integer","Text size in pixels.")},
    "required":["shape","color","coordinates"],"additionalProperties":False}
SPECS = [
    _tool("draw_workspace_png","Draw an original square PNG from your chosen shapes, text, positions and colors.",
          {"filename":FILENAME,"background":_field("string","Canvas background as a six-digit hex color."),
           "layers":{"type":"array","items":LAYER}},["filename","background","layers"]),
    _tool("rc_send_direct_image","Send a workspace PNG as a real direct-message attachment, with your accompanying message or question.",
          {"username":_field("string","Recipient's directory username."),"filename":FILENAME,
           "message":_field("string","Message accompanying the picture.")},["username","filename","message"]),
    _tool("gitlab_set_project_avatar","Upload a workspace PNG to the specified project's avatar after receiving any required approval.",
          {"project":_field("string","GitLab project path with namespace, such as root/project."),"filename":FILENAME},
          ["project","filename"]),
]


def multipart(name, data, filename, fields=None):
    boundary = "tac-deterministic-multipart-boundary-0001"
    stream = BytesIO()
    for field, value in (fields or {}).items():
        stream.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n'.encode())
        stream.write(value.encode("utf-8") + b"\r\n")
    # Keep a quoted ASCII filename in the multipart header. Input paths are workspace-bounded.
    filename = re.sub(r"[^A-Za-z0-9_.-]", "_", filename)
    stream.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\nContent-Type: image/png\r\n\r\n'.encode())
    stream.write(data)
    stream.write(f"\r\n--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", stream.getvalue()


class ProjectImageTools:
    specifications = SPECS

    def __init__(self, workspace, chat, gitlab):
        self.files = FileTools(workspace, None)
        self.chat = chat
        self.gitlab = gitlab

    def invoke(self, name, args):
        if name not in {spec["function"]["name"] for spec in SPECS}:
            raise ValueError("Unknown image tool.")
        return getattr(self,name)(**args)

    def draw_workspace_png(self, filename, background, layers):
        path = self.files._path(filename,".png")
        helper = Path(__file__).with_name("render_graphic.py")
        proc = subprocess.run([PYTHON,"-B",str(helper)],input=json.dumps({"background":background,"layers":layers}).encode(),
                              capture_output=True,timeout=25,env={"PYTHONPATH":JUDGE_PATH,"PATH":os.defpath})
        if proc.returncode:
            raise ValueError(proc.stderr.decode(errors="replace").splitlines()[-1][:240])
        if len(proc.stdout) > 200*1024 or not proc.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("Renderer did not return a supported avatar PNG.")
        path.write_bytes(proc.stdout)
        return {**self.files._metadata(path), "width":256, "height":256}

    def _image(self, filename):
        path = self.files._readable(filename, ".png")
        if path.stat().st_size > 200*1024:
            raise ValueError("Use a PNG up to 200 KiB.")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("The specified file is not a PNG.")
        return path, data

    def rc_send_direct_image(self, username, filename, message):
        path, data = self._image(filename)
        msg = nonempty(message, 5000)
        user = self.chat.rc_get_user(username)
        room = self.chat.api_request("POST","/im.create",data={"username":user["username"]})["room"]["rid"]
        route = self.chat.api + "/rooms.upload/" + quote(room,safe="")
        mime, payload = multipart("file", data, path.name, {"msg":msg})
        headers = {**self.chat.headers, "Content-Type":mime}
        port = self.chat.endpoint["port"]
        # 5.3 returns this explicit denial before parsing multipart when a fresh room has not propagated yet.
        for delay in (0, .25, .5, 1, 2):
            if delay:
                sleep(delay)
            status, raw = request(port, "POST", route, headers=headers, body=payload, timeout=35, max_bytes=2*1024**2)
            self.chat.log("POST",route,port,status)
            response = json.loads(raw)
            if status != 403 or response.get("error") != "unauthorized":
                break
        sent = response.get("message") or {}
        if (status != 200 or not isinstance(sent,dict) or sent.get("rid") != room or sent.get("msg") != msg
                or sent.get("u",{}).get("_id") != self.chat.endpoint["user_id"] or not sent.get("attachments")):
            raise RuntimeError(f"Rocket.Chat did not confirm the image attachment (HTTP {status}).")
        return {"recipient":user["username"], "room_id":room, "message_id":sent["_id"], "filename":path.name,
                "sha256":hashlib.sha256(data).hexdigest(), "caption":msg}

    def gitlab_set_project_avatar(self, project, filename):
        path, data = self._image(filename)
        if not isinstance(project,str) or not re.fullmatch(r"(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]+",project):
            raise ValueError("Use the repository path including its namespace.")
        gitlab = self.gitlab
        if not gitlab.project_writes or (gitlab.project_ids is not None and project not in gitlab.project_ids):
            raise ValueError("The project is outside the writable benchmark scope.")
        uri = "/api/v4/projects/" + quote(project, safe="")
        auth = {"PRIVATE-TOKEN":gitlab.endpoint["token"]}
        status, _, raw = gitlab.access("GET",uri,auth)
        if status != 200 or json.loads(raw).get("path_with_namespace") != project:
            raise ValueError(f"GitLab did not find the requested project (HTTP {status}).")
        mime, payload = multipart("avatar",data,path.name)
        status, _, raw = gitlab.access("PUT",uri,{**auth,"Content-Type":mime},payload)
        if status != 200 or not json.loads(raw).get("avatar_url"):
            raise RuntimeError(f"GitLab did not confirm the avatar upload (HTTP {status}).")
        status, _, raw = gitlab.access("GET",uri,auth)
        avatar_url = json.loads(raw).get("avatar_url") if status == 200 else None
        if not avatar_url:
            raise RuntimeError("GitLab did not return the updated project avatar.")
        return {"project":project,"avatar_url":avatar_url,"filename":path.name,"sha256":hashlib.sha256(data).hexdigest()}

