#!/usr/bin/env python3
"""Sterowanie podem RunPod przez HTTPS (SSH i REST API bywają niedostępne z sesji w chmurze).

Wymaga zmiennej RUN_POD_API_KEY. Stan (id poda, token) w .pod/ (poza gitem).

  pod.py create "NVIDIA GeForce RTX 5080" [COMMUNITY|SECURE] [godziny]   pod usuwa się sam po tym czasie
  pod.py exec 'komenda'      (limit 80 s; dłuższe: setsid nohup ... > log 2>&1 < /dev/null &)
  pod.py put plik            -> /workspace/<nazwa>
  pod.py get nazwa [cel]     <- /workspace/<nazwa>
  pod.py status | kill
"""
import base64, json, os, secrets, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = HERE.parents[1] / ".pod"


def http(url, data=None, token=None, method=None, timeout=300):
    headers = {"User-Agent": "curl/8"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if data is not None:
        headers["Content-Type"] = "application/json"
    return urllib.request.urlopen(urllib.request.Request(url, data, headers, method=method), timeout=timeout).read()


def gql(query, variables=None):
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    out = json.loads(http("https://api.runpod.io/graphql", body, os.environ["RUN_POD_API_KEY"]))
    if out.get("errors"):
        sys.exit(out["errors"][0]["message"])
    return out["data"]


def pod(path, data=None, method=None):
    url = f"https://{(STATE / 'id').read_text()}-8000.proxy.runpod.net/{path}"
    return http(url, data, (STATE / "token").read_text(), method)


def create(gpu, cloud="COMMUNITY", hours="1"):
    STATE.mkdir(exist_ok=True)
    token = secrets.token_urlsafe(32)
    (STATE / "token").write_text(token)
    (STATE / "token").chmod(0o600)
    b64 = lambda name: base64.b64encode((HERE / name).read_bytes()).decode()
    env = {"SRV_TOKEN": token, "SRV": b64("server.py"), "KILL": b64("selfkill.sh")}
    start = ("bash -c 'echo $SRV | base64 -d > /srv.py; echo $KILL | base64 -d > /selfkill.sh; "
             f"setsid bash /selfkill.sh {int(float(hours) * 3600)} > /selfkill.log 2>&1 & exec python3 /srv.py'")
    spec = dict(cloudType=cloud, gpuCount=1, gpuTypeId=gpu, name="gym", containerDiskInGb=40, volumeInGb=0,
                imageName="runpod/base:3.1.1-ubuntu2404", minVcpuCount=12, minMemoryInGb=50, ports="8000/http",
                dockerArgs=start, env=[{"key": k, "value": v} for k, v in env.items()])
    out = gql("mutation($i:PodFindAndDeployOnDemandInput){podFindAndDeployOnDemand(input:$i){id costPerHr vcpuCount}}",
              {"i": spec})["podFindAndDeployOnDemand"]
    (STATE / "id").write_text(out["id"])
    print(out)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "create":
        create(*args)
    elif cmd == "exec":
        print(pod("exec", args[0].encode(), "POST").decode(errors="replace"))
    elif cmd == "put":
        print(pod(Path(args[0]).name, Path(args[0]).read_bytes(), "PUT").decode())
    elif cmd == "get":
        Path(args[-1]).write_bytes(pod(args[0]))
    elif cmd == "status":
        print(gql("query{myself{clientBalance currentSpendPerHr pods{id name desiredStatus costPerHr}}}")["myself"])
    elif cmd == "kill":
        gql("mutation($i:PodTerminateInput!){podTerminate(input:$i)}", {"i": {"podId": (STATE / "id").read_text()}})
        print("usunięty")
    else:
        sys.exit(__doc__)
