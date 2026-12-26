"""How the decisions of the policy, the steps of the physics and the solver iterations belong together. Here, so that the window, the terminal, Claude and an export say the same. No Qt in here."""

from __future__ import annotations

from dataclasses import dataclass

SOLVER = "How often the solver of YARS goes over all joints and contacts within one physics step"
WORDS = """The policy decides some times per second. For each decision YARS calculates a whole number of physics steps. Within one physics step its solver goes over all joints and contacts many times, so that the forces fit together better each time; how often is the number of solver iterations. It is a number and no frequency: the simulated time stands still meanwhile. \
Svenja: 50 decisions per second; 200 physics steps per second, so 4 for each decision; 125 solver iterations within one physics step while she learns, 250 in tests, videos and Live. \
An update is something else: the network changes, after many decisions. A "step" without another word is one decision."""


@dataclass(frozen=True)
class Line:
    one: str
    has: str  # so many of the next smaller thing
    note: str = ""
    wrong: bool = False


def _many(value: float, what: str) -> str:
    number = f"{value:,.0f}" if value == int(value) else f"{value:,.3g}"
    return f"{number} {what}" + ("" if value == 1 else "s")


def chosen(config: dict) -> int:
    """The solver iterations while a run learns, also of an older run. 0: as the robot file says."""
    options = config.get("options", {})
    return options.get("solver_iterations", options.get("iterations", 0))


def lines(task: dict, solver: int | None, every: int = 0) -> list[Line]:
    """From large to small, only what is known. `task`: task.json. `solver`: as in the options, None if it is not a number. `every`: decisions for each update."""
    out, decisions, physics, robot = [], task.get("steps_per_second") or 0, task.get("physics_per_second") or 0, task.get("robot_solver_iterations") or 0
    if every:
        time = _many(every / decisions, "simulated second") + ", then" if decisions else "then"
        out.append(Line("One update", _many(every, "policy decision"), f"{time} the network changes"))
    if decisions:
        out.append(Line("One simulated second", _many(decisions, "policy decision")))
    if decisions and physics:
        wrong = physics % decisions != 0
        out.append(Line("One policy decision", _many(physics / decisions, "physics step"), f"{physics:g} per simulated second" + (". Must be a whole number for each decision, or YARS does not start" if wrong else ""), wrong))
    still = "the simulated time stands still during them"
    if solver is None:
        has = "– solver iterations"
    elif solver or robot:
        has = _many(solver or robot, "solver iteration")
    else:
        has = "as many solver iterations as the robot file says"
    return out + [Line("One physics step", has, f"as the robot file says; {still}" if solver == 0 and robot else still)]


def source(task: dict) -> str:
    """Where the numbers come from that cannot be changed in a run."""
    known, robot = task.get("physics_per_second"), task.get("robot_solver_iterations")
    if known:
        first = "Decisions and physics steps per second come from the robot file."
    else:
        why = "the robot file does not say how many there are" if known == 0 else "this data is from an older POLAR"
        first = f"The decisions per second come from the robot file. The physics steps are not shown, because {why}."
    return f"{first} Tests, videos and Live always use the {_many(robot, 'solver iteration') if robot else 'solver iterations'} of that file."


def sentence(task: dict, solver: int) -> str:
    """The same in one go, for a text."""
    return "; ".join(f"{l.one[0].lower()}{l.one[1:]}: {l.has}" + (f" ({l.note})" if l.note else "") for l in lines(task, solver))
