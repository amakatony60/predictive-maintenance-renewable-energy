% Wind Turbine Power Curve - by Amaka
v = 0:0.5:25; % Wind speed 0 to 25 m/s
P_rated = 2000; % 2kW turbine
v_cut_in = 3; % Start generating
v_rated = 12; % Reach full power
v_cut_out = 25; % Stop for safety

P = zeros(size(v));
for i = 1:length(v)
    if v(i) < v_cut_in || v(i) >= v_cut_out
        P(i) = 0;
    elseif v(i) < v_rated
        % Power grows with cube of wind speed
        P(i) = P_rated * (v(i)^3 - v_cut_in^3) / (v_rated^3 - v_cut_in^3);
    else
        P(i) = P_rated;
    end
end

plot(v, P, 'g-', 'LineWidth', 2)
xlabel('Wind Speed (m/s)')
ylabel('Power Output (W)')
title('Wind Turbine Power Curve - 2kW Turbine')
grid on

fprintf('Cut-in: %d m/s, Rated: %d m/s, Cut-out: %d m/s\n', v_cut_in, v_rated, v_cut_out);
fprintf('At 8 m/s wind, Power = %.0f W\n', P(v==8));