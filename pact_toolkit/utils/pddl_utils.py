"""
Utilities for working with PDDL.

Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""

from unified_planning.io import PDDLReader
from unified_planning.model.fluent import get_all_fluent_exp
from unified_planning.model.fnode import FNode
from unified_planning.plans.plan import ActionInstance
from unified_planning.shortcuts import Not, Problem


def action_from_string(problem: Problem, action_str: str) -> FNode:
    """
    Converts a string representing an abstract action to an actual action instance.

    The fluent string must be in the format:
        action_name(arg1, arg2)

    Args
        problem: The unified-planning problem from which to find actions and parameters.
        action_str: The string expression describing the action.

    Returns
        An action, in unified-planning format, instantiated from the input string.

    Raises
        ValueError: If a string parsing failure occurs.
        UPValueError: If an action or object cannot be found in the unified-planning problem.
    """
    # Validate and preprocess the string.
    # TODO(scastro-bdai): Find a real parser if we need something more complicated.
    if action_str.count("(") != action_str.count(")"):
        raise ValueError(f"Mismatched parentheses in action expression: '{action_str}'")

    action_str = action_str.replace(" ", "")  # Remove all whitespace
    action_str = action_str.replace("(", ",")  # Convert opening parentheses to commas
    action_str = action_str.replace(")", "")  # Remove closing parentheses
    action_str_parts = action_str.split(",")

    # Extract the action instance from the problem.
    if (len(action_str_parts) == 0) or (action_str_parts[0] == ""):
        raise ValueError("Action name cannot be empty.")

    action_name = action_str_parts[0]
    action_params = action_str_parts[1:]
    return ActionInstance(
        action=problem.action(action_name),
        params=[problem.object(param) for param in action_params],
    )


def fluent_from_string(problem: Problem, fluent_str: str) -> FNode:
    """
    Converts a string representing a fluent to an actual fluent object.

    The fluent string must be in the format:
        fluent_name(arg1, arg2)

    Other supported extensions include:
        * not(fluent_name(arg1, arg2))

    Args
        problem: The unified-planning problem from which to find fluents.
        fluent_str: The string expression describing the fluent.

    Returns
        A fluent, in unified-planning format, instantiated from the input string.

    Raises
        ValueError: If a string parsing failure occurs.
        UPValueError: If a fluent or object cannot be found in the unified-planning problem.
    """
    # Validate and preprocess the string.
    # TODO(scastro-bdai): Find a real parser if we need something more complicated.
    # NOTE: I know this is copypasta from `action_from_string`, but I don't want to give such terrible
    # code the privilege of being factored out into a reusable function. It does not deserve this.
    if fluent_str.count("(") != fluent_str.count(")"):
        raise ValueError(f"Mismatched parentheses in fluent expression: '{fluent_str}'")

    fluent_str = fluent_str.replace(" ", "")  # Remove all whitespace
    fluent_str = fluent_str.replace("(", ",")  # Convert opening parentheses to commas
    fluent_str = fluent_str.replace(")", "")  # Remove closing parentheses
    fluent_str_parts = fluent_str.split(",")

    # Extract the fluent instance from the problem.
    negate = False
    if fluent_str_parts[0].lower() == "not":
        negate = True
        fluent_str_parts = fluent_str_parts[1:]

    if (len(fluent_str_parts) == 0) or (fluent_str_parts[0] == ""):
        raise ValueError("Fluent name cannot be empty.")

    fluent = problem.fluent(fluent_str_parts[0])
    fluent_args = [problem.object(term) for term in fluent_str_parts[1:]]
    fluent_instance = fluent(*fluent_args)
    if negate:
        fluent_instance = Not(fluent_instance)

    return fluent_instance


def get_predicate_names_from_domain(pddl_domain_file: str) -> list[str]:
    """
    Gets list of predicate names from a PDDL domain file.

    Args:
        pddl_domain_file: The path to the PDDL domain file to read.

    Returns:
        A list of predicate names.
    """
    problem = PDDLReader().parse_problem(pddl_domain_file)
    return [fluent.name for fluent in problem.fluents]


def get_predicates_from_domain_and_problem(pddl_domain_file: str, pddl_problem_file: str) -> list[FNode]:
    """
    Gets list of predicates from PDDL domain and problem files.

    Args:
        pddl_domain_file: The path to the PDDL domain file to read.
        pddl_problem_file: The path to the PDDL problem file to read, which contains the object instances.

    Returns:
        A list of FNodes representing all the enumerated predicates with instance values.
    """
    problem = PDDLReader().parse_problem(pddl_domain_file, pddl_problem_file)
    fluents = []
    for fluent in problem.fluents:
        fluents.extend(get_all_fluent_exp(problem, fluent))
    return fluents


def get_predicate_names_from_domain_and_problem(pddl_domain_file: str, pddl_problem_file: str) -> list[str]:
    """
    Gets list of predicate names from PDDL domain and problem files.

    Args:
        pddl_domain_file: The path to the PDDL domain file to read.
        pddl_problem_file: The path to the PDDL problem file to read, which contains the object instances.

    Returns:
        A list of strings representing all the enumerated predicates with instance values.
    """
    return [str(predicate) for predicate in get_predicates_from_domain_and_problem(pddl_domain_file, pddl_problem_file)]
