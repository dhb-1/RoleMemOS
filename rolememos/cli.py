"""命令行入口：selftest / play / serve / eval。"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import load_config, ROOT


def _print_result(res: dict) -> None:
    print("=" * 70)
    print(f"对局 {res['game_id']}  模式={res['mode']}  耗时={res['elapsed']}s  轮次={res['rounds']}")
    print(f"胜者：{res['winner']}  存活：{res['alive']}")
    print(f"角色分配：{res['roles']}")
    print(f"LLM 调用：{res['llm_calls']}  失败：{res['llm_errors']}  回退：{res['fallbacks']}  "
          f"越权拦截：{res['denied']}")
    print(f"Token：prompt={res['prompt_tokens']} completion={res['completion_tokens']}")
    print("-" * 70)
    for e in res["public_events"]:
        who = f"{e['speaker']}号" if e["speaker"] else "系统"
        print(f"[R{e['round']}/{e['phase']}] {who}: {e['content']}")
    print("=" * 70)


def run_play(args) -> None:
    from .game import Game
    cfg = load_config(args.config)
    mode = args.mode or cfg.mode
    game = Game(cfg, mode=mode, seed=args.seed)
    res = asyncio.run(game.run())
    _print_result(res)
    out = ROOT / "data" / f"game_{res['game_id']}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存：{out}")


def run_serve(args) -> None:
    import uvicorn
    from .web import create_app
    app = create_app(load_config(args.config), auto_start=args.auto_start, mode=args.mode)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def run_eval(args) -> None:
    from .experiments import run_experiments
    cfg = load_config(args.config)
    res = asyncio.run(run_experiments(cfg, quick=args.quick))
    print(json.dumps(res, ensure_ascii=False, indent=2))


def selftest() -> int:
    from .events import WEREWOLF, SEER, VILLAGER, GOD_ROLES
    from .roles import assign_roles
    from .tokens import count_tokens
    from .store import StateStore
    from .bus import MessageBus
    from .rules import RuleEngine
    from .config import RuleConfig
    from .context import ContextManager, ProtectedView
    from .gateway import ToolGateway
    import tempfile, os

    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and cond

    roles = assign_roles(42)
    check("角色数=9", len(roles) == 9)
    check("3 狼人", sum(1 for r in roles.values() if r == WEREWOLF) == 3)
    check("3 平民", sum(1 for r in roles.values() if r == VILLAGER) == 3)
    check("3 神职", sum(1 for r in roles.values() if r in GOD_ROLES) == 3)
    check("token 估算", count_tokens("狼人杀 nine players") > 0)

    tmp = tempfile.mkdtemp()
    store = StateStore(os.path.join(tmp, "t.db"))
    bus = MessageBus(store, "g1")
    cfg = RuleConfig(sheriff_enabled=False)
    eng = RuleEngine(store, bus, cfg, "g1")
    store.create_game("g1", {}, "b2")
    eng.setup(42)
    check("存活=9", len(eng.st.alive) == 9)

    seer = next(s for s in eng.st.alive if eng.role(s) == SEER)
    villager = next(s for s in eng.st.alive if eng.role(s) == VILLAGER)
    # 可见性：他人私有事件对本玩家不可见
    priv = [e for e in store.all_events("g1")
            if e.visibility.get("scope") == "personal"
            and villager not in e.visibility.get("seats", [])]
    check("他人私有事件不可见", bool(priv) and not priv[0].visible_to(villager, VILLAGER, "good"))

    # 网关拒绝：平民试图查验
    gw = ToolGateway(store, eng, "g1")
    eng.st.phase = "night"
    bad = gw.execute(villager, {"action": "seer_check", "target": 1}, "a1", "night")
    check("网关拦截平民查验", not bad.get("ok"))
    good = gw.execute(seer, {"action": "seer_check", "target": seer % 9 + 1}, "a2", "night")
    check("预言家查验放行", good.get("ok"))

    # 屠边判定
    eng.st.alive = [s for s in eng.st.alive if eng.role(s) != WEREWOLF]
    check("狼全灭→好人胜", eng.check_win() == "good")
    eng.st.winner = None
    from .roles import assign_roles as _ar
    eng.st.roles = _ar(7); eng.st.alive = sorted(eng.st.roles)
    gods = [s for s in eng.st.alive if eng.role(s) in GOD_ROLES]
    eng.st.alive = [s for s in eng.st.alive if s not in gods]
    check("神全灭→狼人胜", eng.check_win() == "werewolf")

    # 上下文权限过滤
    cm = ContextManager(store, bus, "g1", "b2", None, 2000, 300)
    res = cm.get_context(seer, eng.role(seer), "night", 1,
                         ProtectedView(alive=eng.st.alive, facts=["测试"]), "请查验")
    check("上下文非空", len(res.messages) == 2)
    store.close()
    print("\nSELFTEST", "全部通过" if ok else "存在失败")
    return 0 if ok else 1


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="rolememos", description="RoleMemOS 九人局狼人杀 AgentOS")
    sub = parser.add_subparsers(dest="cmd")

    p_st = sub.add_parser("selftest", help="运行无网络的逻辑自检")
    p_play = sub.add_parser("play", help="运行一局完整 LLM 对局")
    p_play.add_argument("--mode", choices=["b0", "b1", "b2"], default=None)
    p_play.add_argument("--seed", type=int, default=None)
    p_play.add_argument("--config", default=None)

    p_serve = sub.add_parser("serve", help="启动监控面板")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--mode", choices=["b0", "b1", "b2"], default="b2")
    p_serve.add_argument("--auto-start", action="store_true")
    p_serve.add_argument("--config", default=None)

    p_eval = sub.add_parser("eval", help="运行对照实验并生成报告")
    p_eval.add_argument("--quick", action="store_true")
    p_eval.add_argument("--config", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "play":
        run_play(args)
        return 0
    if args.cmd == "serve":
        run_serve(args)
        return 0
    if args.cmd == "eval":
        run_eval(args)
        return 0
    parser.print_help()
    return 1
