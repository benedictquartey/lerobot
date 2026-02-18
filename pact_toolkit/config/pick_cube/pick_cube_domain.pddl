;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; PDDL domain for cube picking and placing task ;;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (domain pick-cube)
(:requirements :strips :typing :negative-preconditions)
(:types cube gripper)
(:predicates
    (is_open ?g - gripper)    ; The gripper is open
    (is_closed ?g - gripper)  ; The gripper is closed
    (near ?c - cube)          ; End effector is near the cube
    (holding ?c - cube)       ; The cube is being held by the gripper
    (placed ?c - cube)        ; The cube has been placed at destination
)

(:action open_gripper
    :parameters (?g - gripper)
    :precondition (and
        (is_closed ?g)
    )
    :effect (and
        (is_open ?g)
        (not (is_closed ?g))
    )
)

(:action close_gripper
    :parameters (?g - gripper)
    :precondition (and
        (is_open ?g)
    )
    :effect (and
        (is_closed ?g)
        (not (is_open ?g))
    )
)

(:action approach
    :parameters (?c - cube)
    :precondition (and
        (not (near ?c))
    )
    :effect (and
        (near ?c)
    )
)

(:action pick
    :parameters (?c - cube ?g - gripper)
    :precondition (and
        (near ?c)
        (is_open ?g)
        (not (holding ?c))
    )
    :effect (and
        (holding ?c)
        (is_closed ?g)
        (not (is_open ?g))
    )
)

(:action place
    :parameters (?c - cube ?g - gripper)
    :precondition (and
        (holding ?c)
        (is_closed ?g)
    )
    :effect (and
        (placed ?c)
        (not (holding ?c))
        (is_open ?g)
        (not (is_closed ?g))
    )
)

)
