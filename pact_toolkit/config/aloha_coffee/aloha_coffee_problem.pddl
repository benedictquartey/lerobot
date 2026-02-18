(define (problem aloha-coffee-problem)
(:domain aloha-coffee)
(:objects
    coffee_pod - pod
    machine_lid - lid
    coffee_cup - cup
)
(:init
    (on_table coffee_pod)
    (on_table coffee_cup)
    (closed machine_lid)
)
(:goal
    (and
        (in_machine coffee_pod)
        (in_machine coffee_cup)
    )
)
)
