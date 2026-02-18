;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; PDDL domain for bimanual coffee pod insertion task     ;;;
;;; Robot: ALOHA (dual arm)                                ;;;
;;; Task: Pick pod, open lid, insert pod, place cup        ;;;
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (domain aloha-coffee)
(:requirements :strips :typing :negative-preconditions)
(:types pod cup lid)

(:predicates
    (on_table ?o)     ; Object (pod or cup) is resting on the table
    (picked ?o)       ; Object (pod or cup) is being held by the robot gripper
    (in_machine ?o)   ; Object (pod or cup) has been placed in the coffee machine
    (closed ?l - lid) ; The coffee machine lid is closed
    (open ?l - lid)   ; The coffee machine lid is open
)

(:action pick_pod
    :parameters (?p - pod)
    :precondition (on_table ?p)
    :effect (and
        (picked ?p)
        (not (on_table ?p))
    )
)

(:action open_lid
    :parameters (?l - lid)
    :precondition (closed ?l)
    :effect (and
        (open ?l)
        (not (closed ?l))
    )
)

(:action insert_pod
    :parameters (?p - pod ?l - lid)
    :precondition (and
        (picked ?p)
        (open ?l)
    )
    :effect (and
        (in_machine ?p)
        (not (picked ?p))
    )
)

(:action pick_cup
    :parameters (?c - cup)
    :precondition (on_table ?c)
    :effect (and
        (picked ?c)
        (not (on_table ?c))
    )
)

(:action place_cup
    :parameters (?c - cup)
    :precondition (picked ?c)
    :effect (and
        (in_machine ?c)
        (not (picked ?c))
    )
)

)
