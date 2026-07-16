import os

from biosym.ocp.collocation import Collocation


def main() -> None:
    vis = os.getenv("VIS", "0").lower() in ("1", "true", "yes")
    force_rebuild = os.getenv("FORCE_REBUILD", "0").lower() in ("1", "true", "yes")

    standing_yaml = "tests/collocation/standing2d.yaml"
    walking_yaml = "tests/collocation/walking2d_tracking.yaml"

    print(f"Solving standing first (yaml: {standing_yaml})")
    standing_problem = Collocation(standing_yaml, force_rebuild=force_rebuild)
    standing_solution, standing_globals, standing_info = standing_problem.solve(visualize=vis)
    print(f"Standing solve status: {standing_info.get('status')}")

    print(f"\nSolving walking second (yaml: {walking_yaml})")
    walking_problem = Collocation(walking_yaml, force_rebuild=force_rebuild)
    walking_solution, walking_globals, walking_info = walking_problem.solve(visualize=vis)
    print(f"Walking solve status: {walking_info.get('status')}")

    _ = (standing_solution, standing_globals, walking_solution, walking_globals)


if __name__ == "__main__":
    main()
