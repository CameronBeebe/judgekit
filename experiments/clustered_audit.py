"""Compare identical accepted rows grouped as 80 independent tasks vs 8 tasks."""
import json
from judgekit.audit import audit

if __name__ == "__main__":
    def fixture(group_size):
        return [{"group": f"task-{i // group_size}", "action": "accept", "correct": True}
                for i in range(80)]

    print(json.dumps({"80_distinct_tasks": audit(fixture(1)),
                      "8_tasks_with_10_rows_each": audit(fixture(10))}, indent=2))
