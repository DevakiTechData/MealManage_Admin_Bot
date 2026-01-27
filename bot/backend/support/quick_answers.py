from __future__ import annotations

import re
from typing import Optional


def quick_answer(message: str) -> Optional[str]:
    """
    Fast, deterministic answers for very common admin "where/how" questions.
    Keep output short and human (demo-friendly).
    """
    m = (message or "").strip().lower()
    m = re.sub(r"\s+", " ", m)

    # Student management (AdminFunctionalitiesGuide.txt)
    if "add student" in m or ("add a student" in m) or ("create student" in m):
        return "Go to Manage → Schools → Manage Students, then click Add Student and save."

    if "import student" in m or ("import students" in m):
        return "Go to Manage → School → Import Students, choose the template/file, then click Proceed."

    if "student lookup" in m:
        return "Go to Manage → School → Student lookup."

    if "invite parent" in m or "parent invite" in m or "send parent notification" in m:
        return (
            "Go to Manage → School → Manage Student, find the student, then click Notification / Invite Parent. "
            "The parent will receive an invitation link."
        )

    # Menu / orders / payments (AdminFunctionalitiesGuide.txt)
    if "view menu" in m or ("see menu" in m and "admin" in m):
        return "Go to Manage → Menus → View Menus."

    if "cut-off" in m or "cutoff" in m:
        return (
            "Go to Manage → Menus → View Menus, then edit the Cut-off Date for the menu and click Save."
        )

    if "view/manage orders" in m or ("manage orders" in m and "view" in m) or "view orders" in m:
        return "Go to Manage → Orders → View/Manage Orders."

    if "add payment" in m or "add payments" in m:
        return "Go to Manage → Payments → Add payments, select the student, enter the amount, then Submit."

    # Claim report
    if "claim report" in m or ("claim" in m and "report" in m):
        # If user says it still doesn't work, switch to troubleshooting instead of repeating navigation.
        if any(
            x in m
            for x in [
                "still",
                "unable",
                "not able",
                "can't",
                "cannot",
                "can't generate",
                "cannot generate",
                "not working",
                "error",
                "missing",
                "doesn't show",
                "does not show",
            ]
        ):
            return "\n".join(
                [
                    "What happens when you open Claim Report — is it missing, blank, or showing an error?",
                    "Quick checks:",
                    "- Your role has Reports/Claim Report permission",
                    "- You selected a valid date range (and the school/year if asked)",
                    "- Try a different browser or an incognito window",
                    "What do you see after you try those?",
                ]
            )
        return (
            "Go to Manage → Reports → Claim Report, choose the date range, then run it. "
            "If you don’t see it, check that your role has report permissions enabled."
        )

    # Meal reports
    if "meal report" in m or ("meal" in m and "reports" in m):
        return "Go to Manage → Reports → Meal Reports, then choose the date range (and school if prompted)."

    return None

