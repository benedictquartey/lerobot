(define (problem pick-cube-problem)
(:domain pick-cube)
(:objects
    cube1 - cube
    robot_gripper - gripper
)
(:init
    (is_open robot_gripper)
)
(:goal
    (and
        (placed cube1)
    )
)
)
