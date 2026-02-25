"""
tools.py — Ultimate_Advisor
============================
Mock tool definitions for the Ultimate_Advisor multi-agent system.
Each function is decorated as a LangChain tool so agents can bind and
invoke them via the standard tool-calling interface.

All implementations currently return static mock data; real logic
(database lookups, graph algorithms, etc.) will be substituted in
subsequent development phases.
"""

from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# Tool 1 – Student Profile
# ---------------------------------------------------------------------------

@tool
def get_student_profile(student_id: str) -> dict:
    """Retrieve the academic profile for a given student.

    Contacts the student-records system and returns the student's declared
    major, optional minor, and the full list of courses they have already
    completed with the grade earned in each.

    Args:
        student_id: The university-issued unique identifier for the student
                    (e.g. "U123456").

    Returns:
        A dictionary with the following keys:
            - student_id  (str): Echo of the supplied identifier.
            - major       (str): The student's declared major.
            - minor       (str | None): The student's declared minor, or
                          None if no minor has been declared.
            - completed_courses (list[dict]): A list of course records, each
                          containing:
                              * course_code (str) – e.g. "CS101"
                              * course_name (str) – human-readable title
                              * credits     (int) – credit hours
                              * grade       (str) – letter grade earned

    Example:
        >>> profile = get_student_profile("U123456")
        >>> profile["major"]
        'Computer Science'
    """
    # --- MOCK DATA (replace with real DB query) ---
    return {
        "student_id": student_id,
        "major": "Computer Science",
        "minor": "Mathematics",
        "completed_courses": [
            {"course_code": "CS101", "course_name": "Intro to Programming",      "credits": 3, "grade": "A"},
            {"course_code": "CS201", "course_name": "Data Structures",            "credits": 3, "grade": "B+"},
            {"course_code": "MATH101","course_name": "Calculus I",                "credits": 4, "grade": "A-"},
            {"course_code": "MATH201","course_name": "Calculus II",               "credits": 4, "grade": "B"},
            {"course_code": "ENG101", "course_name": "Academic Writing",          "credits": 3, "grade": "A"},
        ],
    }


# ---------------------------------------------------------------------------
# Tool 2 – Course Prerequisites
# ---------------------------------------------------------------------------

@tool
def get_course_prerequisites(course_code: str) -> list[dict]:
    """Fetch the prerequisite chain for a specific course.

    Queries the course-catalogue service and returns every direct
    prerequisite for the requested course, including the minimum grade
    required and whether each prerequisite is mandatory or may be taken
    concurrently.

    Args:
        course_code: The catalogue code of the course whose prerequisites
                     are being queried (e.g. "CS401").

    Returns:
        A list of prerequisite descriptors.  Each element is a dictionary
        with the following keys:
            - course_code    (str):  Prerequisite course code.
            - course_name    (str):  Human-readable title of the prerequisite.
            - min_grade      (str):  Minimum passing grade required (e.g. "C").
            - concurrent_ok  (bool): True if the prerequisite may be taken in
                             the same semester as the target course.

        Returns an empty list when the course has no prerequisites.

    Example:
        >>> prereqs = get_course_prerequisites("CS301")
        >>> prereqs[0]["course_code"]
        'CS201'
    """
    # --- MOCK DATA (replace with real catalogue API) ---
    mock_prerequisites: dict[str, list[dict]] = {
        "CS301": [
            {"course_code": "CS201", "course_name": "Data Structures",          "min_grade": "C", "concurrent_ok": False},
            {"course_code": "MATH201","course_name": "Calculus II",             "min_grade": "C", "concurrent_ok": False},
        ],
        "CS401": [
            {"course_code": "CS301", "course_name": "Algorithms",               "min_grade": "C", "concurrent_ok": False},
        ],
        "CS450": [
            {"course_code": "CS301", "course_name": "Algorithms",               "min_grade": "B", "concurrent_ok": False},
            {"course_code": "CS350", "course_name": "Operating Systems",        "min_grade": "C", "concurrent_ok": True},
        ],
        "MATH301": [
            {"course_code": "MATH201","course_name": "Calculus II",             "min_grade": "C", "concurrent_ok": False},
        ],
    }
    return mock_prerequisites.get(course_code, [])


# ---------------------------------------------------------------------------
# Tool 3 – Degree Progress Evaluation
# ---------------------------------------------------------------------------

@tool
def evaluate_degree_progress(completed_courses: list[str], major: str) -> dict:
    """Audit a student's completed coursework against their degree requirements.

    Compares the list of courses the student has finished against the
    canonical graduation checklist for the declared major and identifies
    any outstanding obligations.

    Args:
        completed_courses: A flat list of course codes the student has
                           already passed (e.g. ["CS101", "CS201", "MATH101"]).
        major:             The student's declared major exactly as it appears
                           in the degree catalogue (e.g. "Computer Science").

    Returns:
        A dictionary with the following keys:
            - major               (str):  Echo of the input major.
            - total_required      (int):  Total courses required to graduate.
            - total_completed     (int):  Number of required courses the student
                                  has already finished.
            - completion_pct      (float): Percentage of degree completed
                                  (0.0 – 100.0).
            - missing_required    (list[str]): Course codes that are required
                                  for graduation but not yet completed.
            - missing_electives   (int):  Number of elective credits still
                                  needed (exact courses to be chosen later).
            - on_track            (bool): Heuristic flag – True when the
                                  student is progressing at the expected pace.

    Example:
        >>> audit = evaluate_degree_progress(["CS101", "CS201"], "Computer Science")
        >>> "CS301" in audit["missing_required"]
        True
    """
    # --- MOCK DATA (replace with real degree-audit engine) ---
    required_courses_by_major: dict[str, list[str]] = {
        "Computer Science": [
            "CS101", "CS201", "CS301", "CS401", "CS450",
            "CS350", "CS460", "MATH101", "MATH201", "MATH301",
            "ENG101",
        ],
    }

    required = required_courses_by_major.get(major, [])
    completed_set = set(completed_courses)
    missing = [c for c in required if c not in completed_set]
    total_req = len(required)
    total_done = total_req - len(missing)

    return {
        "major": major,
        "total_required": total_req,
        "total_completed": total_done,
        "completion_pct": round((total_done / total_req) * 100, 1) if total_req else 0.0,
        "missing_required": missing,
        "missing_electives": 2,          # mock: 2 elective slots remain
        "on_track": len(missing) <= 6,
    }


# ---------------------------------------------------------------------------
# Tool 4 – DAG Semester Plan Generator
# ---------------------------------------------------------------------------

@tool
def generate_dag_semester_plan(missing_courses: list[str], max_credits: int) -> dict:
    """Generate an optimised multi-semester course plan using topological sort.

    Placeholder for the full Directed Acyclic Graph (DAG) scheduling
    algorithm.  In the production implementation this function will:
        1. Build a prerequisite DAG from the course catalogue.
        2. Apply Kahn's algorithm (or DFS-based topological sort via NetworkX)
           to determine a valid course ordering.
        3. Greedily pack courses into semesters without exceeding max_credits.
        4. Return the resulting semester-by-semester schedule.

    Args:
        missing_courses: Ordered or unordered list of course codes that the
                         student still needs to complete (e.g. ["CS301",
                         "CS401", "MATH301"]).
        max_credits:     The maximum number of credit hours the student is
                         permitted or willing to take per semester (e.g. 18).

    Returns:
        A dictionary with the following keys:
            - semesters (list[dict]): An ordered list of semester plans.
                Each semester dict contains:
                    * label        (str):       Human-readable label, e.g.
                                               "Semester 1 (Fall 2025)".
                    * courses      (list[str]): Course codes scheduled in
                                               that semester.
                    * total_credits (int):      Sum of credits for that term.
            - total_semesters (int):  Number of semesters in the plan.
            - warnings        (list[str]): Any scheduling conflicts or
                              notes the student should be aware of.

    Note:
        This is a STUB.  The 'semesters' list currently contains hard-coded
        mock data.  Replace with the real DAG algorithm (see planning_engine.py
        in Phase 2) before deploying to production.

    Example:
        >>> plan = generate_dag_semester_plan(["CS301", "CS401"], max_credits=15)
        >>> plan["total_semesters"]
        2
    """
    # --- MOCK DATA (replace with NetworkX DAG + topological sort) ---
    mock_plan = [
        {
            "label": "Semester 1 (Fall 2025)",
            "courses": missing_courses[:2] if len(missing_courses) >= 2 else missing_courses,
            "total_credits": 6,
        },
        {
            "label": "Semester 2 (Spring 2026)",
            "courses": missing_courses[2:4] if len(missing_courses) >= 4 else missing_courses[2:],
            "total_credits": 6,
        },
        {
            "label": "Semester 3 (Fall 2026)",
            "courses": missing_courses[4:] if len(missing_courses) > 4 else [],
            "total_credits": len(missing_courses[4:]) * 3,
        },
    ]

    # Drop empty semesters
    mock_plan = [s for s in mock_plan if s["courses"]]

    return {
        "semesters": mock_plan,
        "total_semesters": len(mock_plan),
        "warnings": [
            "DAG algorithm not yet implemented — plan is illustrative only.",
            f"Credit cap of {max_credits} hrs/semester not enforced in mock mode.",
        ],
    }
