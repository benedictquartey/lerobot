"""
Utilities for processing predicates information for skill composition data annotation.

Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""

import re


def generate_predicates_prompt(pddl_domain_file: str, prompt_str: str) -> str:
    """
    Generates a prompt string for automated predicate labeling via VLMs.
    TODO(scastro-bdai): This does not yet support predicates with arguments.

    The predicates in the PDDL file must be arranged in a format like this:
    (:predicates
        (oven_open)     ; The oven door is fully opened
        (oven_checked)  ; The oven has been inspected by the robot
        (tray_stowed)   ; The oven tray is fully pushed into the oven
        (tray_checked)  ; The oven tray has been inspected by the robot
        (bagel_on_tray) ; The bagel is on the oven tray
        (bagel_cooked)  ; The bagel has been cooked in the oven
    )

    Your system prompt needs to contain a token named ${PREDICATES_WITH_COMMENTS},
    which will be replaced by the generated string from this function.

    Args:
        pddl_domain_file: The path to the PDDL domain file to read.
        prompt_str: The string containing the original prompt.

    Returns:
        The modified prompt with the predicates and comments.
    """
    predicate_string = ""
    predicates_started = False
    with open(pddl_domain_file, "r") as f:
        for line in f.readlines():
            if "(:predicates" in line:
                predicates_started = True
                continue

            if predicates_started:
                if line.strip() == ")":
                    break

                # Find a predicate name
                result = re.search(r"\(([^\)]+)\)", line)
                if result is None or len(result.groups()) < 1:
                    continue
                predicate_name = result.group(1).split()[0]

                # Find a corresponding comment
                comment_split = line.split(";", 1)
                if len(comment_split) < 2:
                    raise ValueError("Must include a comment with the predicate using the ; string.")
                predicate_comment = comment_split[1].lstrip()

                predicate_string += f"  {predicate_name}: {predicate_comment}\n"

    modified_prompt = prompt_str.replace("${PREDICATES_WITH_COMMENTS}", predicate_string)
    return modified_prompt
