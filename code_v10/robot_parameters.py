from roboticstoolbox import DHRobot, RevoluteDH

# ------------------------------------------------------------
# Build UR10 robot from DH parameters
# ------------------------------------------------------------
def build_ur10() -> DHRobot:
    # Valores Standard do UR10 
    a     = [0, -0.612, -0.5723, 0, 0, 0]
    d     = [0.1273, 0, 0, 0.163941, 0.1157, 0.0922]
    alpha = [1.570796327, 0, 0, 1.570796327, -1.570796327, 0]

    mass = [7.1, 12.7, 4.27, 2.000, 2.000, 0.365]
    center_of_mass = [
        [0.021, 0.0,   0.027],
        [0.38,  0.0,   0.158],
        [0.24,  0.0,   0.068],
        [0.0,   0.007, 0.018],
        [0.0,   0.007, 0.018],
        [0.0,   0.0,  -0.026],
    ]

    links = []
    for i in range(6):
        link = RevoluteDH(
            d=d[i],
            a=a[i],
            alpha=alpha[i],
            m=mass[i],
            r=center_of_mass[i],
        )
        links.append(link)

    robot = DHRobot(
        links,
        name="UR10",
        manufacturer="Universal Robotics",
    )

    return robot