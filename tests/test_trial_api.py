"""试算 API：/api/jobs/<id>/trial 的只读性、版本号与过期提示场景。"""

import pytest

from app.server import create_app


@pytest.fixture()
def client():
    app = create_app(workspace_bytes=96)  # 12 元素，最大宽 4
    app.testing = True
    return app.test_client()


def _post(client, width):
    return client.post("/api/jobs", json={"row": list(range(width))})


def build_order_sensitive(client):
    """与 test_trial 相同的顺序敏感布局，返回四个单号。"""
    a = _post(client, 2).get_json()   # [0,9) 借宽 W=3，暂停
    b = _post(client, 1).get_json()   # [9,12) 精确 W=1，暂停
    q = _post(client, 1).get_json()   # 排队
    t = _post(client, 3).get_json()   # 排队，目标
    assert a["state"] == b["state"] == "ready"
    assert q["state"] == t["state"] == "queued"
    return a, b, q, t


def test_trial_endpoint_returns_minimum_order(client):
    a, b, q, t = build_order_sensitive(client)
    r = client.post(f"/api/jobs/{t['id']}/trial")
    assert r.status_code == 200
    data = r.get_json()
    assert data["status"] == "feasible"
    assert data["resume_order"] == [b["id"], a["id"]]
    assert data["target_region"] == [0, 9]
    assert data["paused_count"] == 2
    assert data["state_version"] == 4  # 四次提交，每次自增


def test_trial_endpoint_is_readonly(client):
    a, b, q, t = build_order_sensitive(client)
    before = client.get("/api/status").get_json()
    client.post(f"/api/jobs/{t['id']}/trial")
    client.post(f"/api/jobs/{t['id']}/trial")  # 连查两次
    after = client.get("/api/status").get_json()
    assert before["state_version"] == after["state_version"]
    assert before["jobs"] == after["jobs"]
    assert before["free_regions_elements"] == after["free_regions_elements"]


def test_trial_unknown_job_404(client):
    r = client.post("/api/jobs/nope/trial")
    assert r.status_code == 404
    assert "不存在" in r.get_json()["error"]


def test_staleness_after_new_job_enqueued(client):
    """自测要求：查询后有新单入队，前端应能据版本号提示重查。"""
    a, b, q, t = build_order_sensitive(client)
    trial_resp = client.post(f"/api/jobs/{t['id']}/trial").get_json()
    version_at_query = trial_resp["state_version"]

    # 查询期间有新单入队
    new_job = _post(client, 2).get_json()
    assert new_job["state"] == "queued"
    current = client.get("/api/status").get_json()
    assert current["state_version"] == version_at_query + 1

    # 用新快照重查，候选环境已变（新排队单也参与分区），结果仍可读
    retried = client.post(f"/api/jobs/{t['id']}/trial").get_json()
    assert retried["state_version"] == current["state_version"]


def test_staleness_after_paused_job_starts_running(client):
    a, b, q, t = build_order_sensitive(client)
    version_at_query = client.post(
        f"/api/jobs/{t['id']}/trial"
    ).get_json()["state_version"]

    # 有暂停单开始推理并跑完释放：区段与队列都变动
    client.post(f"/api/jobs/{b['id']}/resume")
    current = client.get("/api/status").get_json()
    assert current["state_version"] > version_at_query
    # 释放后队列被重新安置，再查得到的是新结论而非旧结论
    retried = client.post(f"/api/jobs/{t['id']}/trial").get_json()
    assert retried["state_version"] == current["state_version"]


def test_trial_too_many_paused_reports_reason(client):
    # 换一个大容量 app：90 元素，放 9 张宽 1 暂停单
    big = create_app(workspace_bytes=720)
    big.testing = True
    c2 = big.test_client()
    for _ in range(9):
        r = c2.post("/api/jobs", json={"row": [1.0]})
        assert r.get_json()["state"] == "ready"
    target = c2.post("/api/jobs", json={"row": list(range(25))}).get_json()
    assert target["state"] == "queued"
    data = c2.post(f"/api/jobs/{target['id']}/trial").get_json()
    assert data["status"] == "too_many_paused"
    assert "8 张" in data["reason"]
    # 状态版本不被试算改动
    assert c2.get("/api/status").get_json()["state_version"] == 10


def test_trial_infeasible_reports_reason(client):
    _post(client, 1)  # 暂停占 [0,3)
    _post(client, 4)  # 宽 4 需 12 元素，排队
    q2 = _post(client, 4)  # 同样排队，目标
    data = client.post(f"/api/jobs/{q2.get_json()['id']}/trial").get_json()
    assert data["status"] == "infeasible"
    assert data["resume_order"] == []
    assert "枚举" in data["reason"]


def test_trial_already_ready(client):
    holder = _post(client, 2).get_json()     # 占 [0,9)
    target = _post(client, 1).get_json()     # 剩余 [9,12) 放得下，直接 READY
    assert target["state"] == "ready"
    # 暂停单自身也可查：当前已持区，无需继续任何单
    body = client.post(f"/api/jobs/{holder['id']}/trial").get_json()
    assert body["status"] == "already_ready"
    assert body["resume_order"] == []
