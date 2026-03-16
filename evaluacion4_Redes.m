%% UNET - DECANATO DE POSTGRADO
% EVALUACIÓN #4: Implementación de 3 Redes Neuronales Diferentes
clear; clc; close all;

%% --- EXPERIMENTO 1: Clasificación con Patternnet ---
% Dataset: Iris (Clasificación de 3 tipos de flores)
[x1, t1] = iris_dataset; 

% Parámetros: 1 capa oculta con 10 neuronas. Algoritmo: Scaled Conjugate Gradient.
net1 = patternnet(10);
net1.divideParam.trainRatio = 70/100;
net1.divideParam.valRatio = 15/100;
net1.divideParam.testRatio = 15/100;

[net1, tr1] = train(net1, x1, t1);
y1 = net1(x1);

% Gráfica de resultados
figure('Name', 'Experimento 1: Iris');
plotconfusion(t1, y1); % Matriz de confusión

%% --- EXPERIMENTO 2: Regresión con Fitnet ---
% Dataset: Bodyfat (Estimación de porcentaje de grasa corporal)
[x2, t2] = bodyfat_dataset;

% Parámetros: 2 capas ocultas [15, 10]. Algoritmo: Levenberg-Marquardt.
net2 = fitnet([15, 10]); 
net2.trainParam.epochs = 500;
net2.trainParam.goal = 1e-6;

[net2, tr2] = train(net2, x2, t2);
y2 = net2(x2);

% Gráfica de resultados
figure('Name', 'Experimento 2: Bodyfat');
plotperf(tr2); % Curva de aprendizaje

%% --- EXPERIMENTO 3: Clustering con Self-Organizing Map (SOM) ---
% Dataset: Simple Cluster (Agrupamiento de datos 2D)
[x3, t3] = simplecluster_dataset;

% Parámetros: Topología de 10x10 neuronas.
net3 = selforgmap([10 10]);
net3.trainParam.epochs = 200;

[net3, tr3] = train(net3, x3);
y3 = net3(x3);

% Gráfica de resultados
figure('Name', 'Experimento 3: SOM');
plotsomhits(net3, x3); % Mapa de impactos
