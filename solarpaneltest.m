% Solar Panel I-V Curve - by Amaka
V = 0:0.5:22; % Voltage from 0 to 22V
Isc = 8.5; % Short circuit current
Voc = 22; % Open circuit voltage

% Simple solar model
I = Isc * (1 - (V/Voc).^2);
I(I<0) = 0;

P = V .* I; % Power = Voltage x Current

plot(V, I, 'b-', 'LineWidth', 2)
hold on
plot(V, P, 'r--', 'LineWidth', 2)
xlabel('Voltage (V)')
ylabel('Current (A) / Power (W)')
title('Solar Panel I-V and P-V Curve')
legend('Current', 'Power')
grid on

[maxP, idx] = max(P);
fprintf('Max Power = %.1f W at %.1f V\n', maxP, V(idx));