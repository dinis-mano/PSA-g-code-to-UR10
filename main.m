% Para informação extra:
%  - errors: Nº de erros ocorridos durante o código
%  - unknown_codes: Codigos não reconhecidos pelo programa
%  - tool_path: movimento de juntas para a peça pedida

close all; clear all; clc;

%% File processing
filename = 'gcode_simple.nc';
fileID = fopen(filename, 'r');

% Check if the file opened successfully
if fileID == -1
    error('Could not open file. Check the path and filename.');
end

% Initialize a cell array to store lines
gcodeData = {};

% Read line-by-line until the end of the file
while ~feof(fileID)
    currentLine = fgetl(fileID);
    
    % Only add if it's not an empty line
    if ischar(currentLine)
        gcodeData{end+1, 1} = currentLine; %#ok<SAGROW>
    end
end

fclose(fileID);

%% Initialize Robot parameters

a = [0, -0.612, -0.5723, 0, 0, 0]';
d = [0.1273, 0, 0, 0.163941, 0.1157, 0.0922]';
alpha = [1.570796327, 0, 0, 1.570796327, -1.570796327, 0]';
theta = zeros(6,1);

DH = [theta d a alpha];

mass = [7.1, 12.7, 4.27, 2.000, 2.000, 0.365];
center_of_mass = [
    0.021, 0, 0.027
    0.38, 0, 0.158
    0.24, 0, 0.068
    0.0, 0.007, 0.018
    0.0, 0.007, 0.018
    0, 0, -0.026  ];    

robot = SerialLink(DH, ...
    'name', 'UR10', 'manufacturer', 'Universal Robotics');

% add the mass data, no inertia available
links = robot.links;
for i=1:6
    links(i).m = mass(i);
    links(i).r = center_of_mass(i,:);
end

%% File interpertation
current_position = [0 0 0]';
previous_position = [0 0 0]';
stop_code = 0;
unknown_codes = string.empty;
errors = 0;
tool_path = [0 0 0 0 0 0];

% Start at 2, because line 1 is always %
for line_file = 2:size(gcodeData, 1) % Read every line

    % If stop, then finish file reading
    if stop_code
        break
    end

    % Split the line into individual parts
    line_parts = split(gcodeData(line_file), ' ');
    
    % Remove N-codes from lines
    isNCode = startsWith(line_parts, 'N', 'IgnoreCase', true);
    line_parts(isNCode) = []; % This deletes those elements from the array
    
   
    for i = 1:numel(line_parts) % Check each command in line
        command = line_parts(i);
           
        % Check if it is a STOP command
        if strcmpi(command, 'M30')
            stop_code = 1;
            % Need to add the Stop tree and go to 0,0
            break; % Stop reading the line and stops the program
        end
       
        
        % Check if it is a comment and skips the line
        if startsWith(command, ';') || startsWith(command, '(') || startsWith(command, '%') 
            break; % Stop reading the line and skips to the next
        end


        % Skip empty commands (occurs if there are double spaces)
        if strlength(command) == 0
            continue; % Skip this command
        end


        % Check if the command is a position and update position
        if startsWith(command, 'X', 'IgnoreCase', true)
            current_position(1) = str2double(extractAfter(command, 1));
        elseif startsWith(command, 'Y', 'IgnoreCase', true)
            current_position(2) = str2double(extractAfter(command, 1));
        elseif startsWith(command, 'Z', 'IgnoreCase', true)
            current_position(3) = str2double(extractAfter(command, 1));
        else
            % Error, in case of Code not understood
            errors = errors + 1;
            if ~any(strcmp(unknown_codes, command))
                unknown_codes(end+1) = command;
            end
            % fprintf('ERROR: Command not known -> %s\n', string(command));
        end
    end

    % If robot has moved
    if ~isequal(current_position, previous_position)
        % Print current position
        fprintf('Line %d: X=%.2f, Y=%.2f, Z=%.2f\n', line_file, current_position(1), current_position(2), current_position(3));

        % Determine the path using linear movements
        path_command = move_lin(robot, previous_position, current_position, tool_path(end, :), 100);

        % Add path to the total tool_path
        tool_path = [tool_path; path_command];

        % Reset previous_position
        previous_position = current_position;
    end
end

