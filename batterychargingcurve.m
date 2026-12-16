% Battery Charging Curve - by Amaka
t = 0:0.1:5; % Time 0 to 5 hours
Capacity = 100; % 100 Ah battery

% CC-CV Charging: Constant Current then Constant Voltage
SOC = 100 * (1 - exp(-t/1.5)); % State of Charge
SOC(SOC>100) = 100;

% Voltage rises then stays at 14.4V
V = 11.5 + 2.9 * (1 - exp(-t/1.2));
V(V>14.4) = 14.4;

% Current drops after 80% SOC
I = 20 * exp(-t/2);
I(t<2.5) = 20;

subplot(2,1,1)
plot(t, SOC, 'b-', 'LineWidth', 2)
xlabel('Time (hours)')
ylabel('State of Charge (%)')
title('Battery Charging - 100Ah Battery')
grid on

subplot(2,1,2)
plot(t, V, 'r-', 'LineWidth', 2)
hold on
plot(t, I, 'g--', 'LineWidth', 2)
xlabel('Time (hours)')
ylabel('Voltage (V) / Current (A)')
legend('Voltage', 'Current')
grid on

fprintf('Battery reaches 80%% in %.1f hours\n', t(find(SOC>=80,1)));
fprintf('Full charge voltage = %.1f V\n', max(V));