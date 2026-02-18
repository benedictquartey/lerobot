(define (problem pack-cubes-problem)
(:domain pack-cubes)
(:objects
    red_cube - cube
    green_cube - cube
    yellow_cube - cube
    orange_cube - cube
)
(:init
    (in_start_area red_cube)
    (in_start_area green_cube)
    (in_start_area yellow_cube)
    (in_start_area orange_cube)
)
(:goal
    (and
        (in_container red_cube)
        (in_container green_cube)
        (in_container yellow_cube)
        (in_container orange_cube)
    )
)
)
