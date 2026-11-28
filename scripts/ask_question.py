from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.agents.nodes import AgentRuntime
from src.agents.workflow import run_agent


def main() -> int:
    parser = argparse.ArgumentParser(description="Pose une question à MaintiDoc_SAN en CLI.")
    parser.add_argument("question")
    parser.add_argument("--visual-query", default=None)
    parser.add_argument("--image", default=None, help="Image utilisateur à analyser (png/jpg/jpeg/webp).")
    parser.add_argument("--roles", default="admin")
    args = parser.parse_args()

    settings = get_settings()
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    user_images = None
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise SystemExit(f"Image introuvable : {image_path}")
        user_images = [image_path.read_bytes()]
    runtime = AgentRuntime(settings)
    try:
        out = run_agent(runtime, args.question, user_roles=roles, visual_query=args.visual_query,
                        actor="cli", user_images=user_images)
    finally:
        runtime.close()

    answer = out.get("answer")
    print("status:", out.get("status"))
    if answer is not None:
        print("answer:", answer.answer)
        print("citations:", [c.ref for c in answer.citations])
        if answer.uncertainties:
            print("uncertainties:", answer.uncertainties)
        if answer.clarification_question:
            print("clarification:", answer.clarification_question)
    print("steps:")
    for step in out.get("steps", []):
        print("-", step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
