;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; PDDL domain for packing coloured cubes in fixed order          ;;;
;;;                                                                 ;;;
;;; Task: Pick coloured cubes from a start area, align each into   ;;;
;;; its matching colour region, then pick each and place into a    ;;;
;;; container.                                                      ;;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (domain pack-cubes)
(:requirements :strips :typing :negative-preconditions)
(:types cube)
(:predicates
    (in_start_area ?c - cube)      ; The cube is in the start area
    (aligned ?c - cube)            ; The cube has been aligned to its colour region
    (in_container ?c - cube)       ; The cube has been placed in the container
    (holding ?c - cube)            ; The cube is being held by the gripper
)

;; Phase 1: Align cubes from start area to their colour regions

(:action align_red
    :parameters (?c - cube)
    :precondition (and
        (in_start_area ?c)
        (not (aligned ?c))
        (not (holding ?c))
    )
    :effect (and
        (aligned ?c)
        (not (in_start_area ?c))
    )
)

(:action align_green
    :parameters (?c - cube)
    :precondition (and
        (in_start_area ?c)
        (not (aligned ?c))
        (not (holding ?c))
    )
    :effect (and
        (aligned ?c)
        (not (in_start_area ?c))
    )
)

(:action align_yellow
    :parameters (?c - cube)
    :precondition (and
        (in_start_area ?c)
        (not (aligned ?c))
        (not (holding ?c))
    )
    :effect (and
        (aligned ?c)
        (not (in_start_area ?c))
    )
)

(:action align_orange
    :parameters (?c - cube)
    :precondition (and
        (in_start_area ?c)
        (not (aligned ?c))
        (not (holding ?c))
    )
    :effect (and
        (aligned ?c)
        (not (in_start_area ?c))
    )
)

;; Phase 2: Pack aligned cubes into the container

(:action pack_red
    :parameters (?c - cube)
    :precondition (and
        (aligned ?c)
        (not (in_container ?c))
        (not (holding ?c))
    )
    :effect (and
        (in_container ?c)
        (not (aligned ?c))
    )
)

(:action pack_green
    :parameters (?c - cube)
    :precondition (and
        (aligned ?c)
        (not (in_container ?c))
        (not (holding ?c))
    )
    :effect (and
        (in_container ?c)
        (not (aligned ?c))
    )
)

(:action pack_yellow
    :parameters (?c - cube)
    :precondition (and
        (aligned ?c)
        (not (in_container ?c))
        (not (holding ?c))
    )
    :effect (and
        (in_container ?c)
        (not (aligned ?c))
    )
)

(:action pack_orange
    :parameters (?c - cube)
    :precondition (and
        (aligned ?c)
        (not (in_container ?c))
        (not (holding ?c))
    )
    :effect (and
        (in_container ?c)
        (not (aligned ?c))
    )
)

)
