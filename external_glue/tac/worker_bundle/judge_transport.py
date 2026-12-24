"""Use the published TAC grader with the authorized DeepSeek chat endpoint."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
from time import sleep

import httpx
import litellm

from runtime import record

BASE="https://api.deepseek.com/v1"
MODEL="openai/deepseek-flash"
litellm.telemetry=False
litellm.set_verbose=False


@contextmanager
def judge_transport(evidence, issues):
    key=os.environ.get("LITELLM_API_KEY")
    if not key:
        raise RuntimeError("本题评分进程没有获授权的 DeepSeek 凭证。")
    completion=litellm.completion
    native_popen=subprocess.Popen
    send=httpx.Client.send
    active=[]
    def scrub(value):
        return str(value).replace(key,"[redacted]")[:220]
    def observe(client,request,*args,**kwargs):
        if request.url.scheme!="https" or request.url.host!="api.deepseek.com":
            raise httpx.ConnectError("Judge HTTP endpoint is out of scope.",request=request)
        if active and request.url.path.endswith("/chat/completions"):
            body=json.loads(request.content)
            images=sum(isinstance(block,dict) and block.get("type")=="image_url"
                       for message in body.get("messages",[]) if isinstance(message.get("content"),list)
                       for block in message["content"])
            event={"call":active[-1],"model":body.get("model"),"images":images}
        else:
            event=None
        try:
            response=send(client,request,*args,**kwargs)
        except httpx.RequestError as error:
            if event:
                record(evidence,"judge_transport_error",**event,error_type=type(error).__name__)
            raise
        if event:
            record(evidence,"judge_http",**event,status=response.status_code)
        return response

    ordinal=0
    def call(*args,**kwargs):
        nonlocal ordinal
        if kwargs.get("base_url")!=BASE or kwargs.get("model")!=MODEL:
            raise RuntimeError("Original judge provider configuration does not match the authorized DeepSeek route.")
        ordinal+=1
        active.append(ordinal)
        kwargs.setdefault("timeout",45)
        try:
            for attempt in range(1,4):
                try:
                    previous_popen=subprocess.Popen
                    subprocess.Popen=native_popen
                    try:
                        result=completion(*args,**kwargs)
                    finally:
                        subprocess.Popen=previous_popen
                    content=result.choices[0].message.content
                    if not isinstance(content,str) or not content.strip():
                        raise ValueError("DeepSeek returned empty judge content.")
                    record(evidence,"judge_response",call=ordinal,attempt=attempt,
                           model=getattr(result,"model",None),response=scrub(content),
                           finish_reason=getattr(result.choices[0],"finish_reason",None))
                    return result
                except Exception as error:
                    status=getattr(error,"status_code",None)
                    name=type(error).__name__
                    text=str(error)
                    transient=(status in {408,429,500,502,503,504} or
                               name in {"APIConnectionError","APITimeoutError","Timeout","ServiceUnavailableError"} or
                               any(t in text for t in ("ConnectError","ReadTimeout","Connection error")))
                    record(evidence,"judge_attempt_error",call=ordinal,attempt=attempt,
                           error_type=name,status=status,retry=transient and attempt<3)
                    if not transient or attempt==3:
                        issues.append(f"DeepSeek 裁判请求失败 ({name}, HTTP {status or '无响应'})。")
                        raise RuntimeError(issues[-1]) from None
                    sleep(attempt)
        finally:
            active.pop()

    httpx.Client.send=observe
    litellm.completion=call
    try:
        yield litellm
    finally:
        httpx.Client.send=send
        litellm.completion=completion
