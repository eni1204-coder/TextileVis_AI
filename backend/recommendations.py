# Defect recommendation database
recommendations = {
    "hole": {
        "title": "Hole Detected",
        "severity": "High",
        "description": "A hole or opening has been identified in the fabric.",
        "inspection": [
            "Inspect the size and location of the hole.",
            "Check whether surrounding fabrics are damaged.",
        ],
        "recommendations": [
            "If the affected area is suitable, do some low-profile patchings.",
            "Follow the manufacturer's fabric care instructions.",
        ],
    },
    "stain": {
        "title": "Stain Detected",
        "severity": "Medium",
        "description": (
            "A visible discoloration or stain has been identified on the fabric."
        ),
        "inspection": [
            "Identify and check the fabric composition.",
        ],
        "recommendations": [
            "Identify the stain type before selecting a treatment.",
            "Test any cleaning method on an inconspicuous area.",
            "Follow the manufacturer's fabric care instructions.",
        ],
    },
    "missing yarn": {
        "title": "Broken Yarn Detected",
        "severity": "High",
        "description": (
            "A possible yarn break or disruption has been identified."
        ),
        "inspection": [
            "Inspect the affected weave.",
            "Check surrounding yarn continuity.",
            "Determine whether the damage is localized.",
        ],
        "recommendations": [
            "Try to overlap a new strand (or join the ends with a short tail) "
            "and weave in the loose ends.",
        ],
    },
    "needle mark": {
        "title": "Needle Mark Detected",
        "severity": "Low",
        "description": "A wrinkle or crease has been identified.",
        "inspection": [
            "Check whether the crease is temporary.",
            "Identify the fabric composition.",
        ],
        "recommendations": [
            "Consider suitable pressing or steaming.",
            "Follow the manufacturer's fabric care instructions.",
        ],
    },
}


def get_recommendation(defect: str) -> dict:
    """Return the recommendation entry for a standardized defect name."""
    key = str(defect).lower().strip()
    result = recommendations.get(key)

    if result is None:
        return {
            "title": "Unknown Defect",
            "severity": "Requires Review",
            "description": (
                "The predicted defect does not have a registered recommendation."
            ),
            "inspection": [
                "Perform a manual fabric inspection.",
            ],
            "recommendations": [
                "Try again with another image.",
            ],
        }

    return result


def display_recommendation(defect: str) -> None:
    """Print a formatted recommendation report to the console."""
    result = get_recommendation(defect)

    print("\n========== TEXIINSPECT AI ==========")
    print(f"\n{result['title']}")
    print(f"Severity: {result['severity']}")

    print("\nDescription:")
    print(result["description"])

    print("\nInspection Checklist:")
    for item in result["inspection"]:
        print("-", item)

    print("\nRecommended Actions:")
    for item in result["recommendations"]:
        print("-", item)

    print("\n====================================")


if __name__ == "__main__":
    display_recommendation("hole")
