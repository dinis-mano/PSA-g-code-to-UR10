function path = move_lin(robot, point_i,point_f, q_i, N)
    dr = (point_f - point_i)/N;
    Q = q_i;

    path = zeros(N, 6);
    for n = 1:N
        J  = robot.jacob0(Q);
        JI = pinv(J);
        v = [dr; 0; 0; 0];
        dq = JI * v;        % obtain dr=[dx dy]'
        Q = Q + dq';         % update robot joints
        path(n, :) = Q;      % accumulate Q
    end
end