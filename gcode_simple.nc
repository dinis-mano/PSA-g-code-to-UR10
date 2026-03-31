%
(Programa Teste simples)
N100 G21 G17 G90 F100
N110 M03 S1000
N120 G00 X5 Y5                 ; point B
N130 G01 X5 Y5 Z-1             ; point B
N140 G01 X5 Y15 Z-1            ; point C
N150 G01 X9 Y19 Z-1 I4 J0      ; point D
N160 G01 X23 Y19 Z-1           ; point E
N170 G01 X32 Y5 Z-1            ; point F
N180 G01 X21 Y5 Z-1            ; point G
N190 G01 X21 Y8 Z-1            ; point H
N200 G01 X19 Y10 Z-1 I-2 J0    ; point I
N210 G01 X13 Y10 Z-1           ; point J
N220 G01 X11 Y8 Z-1 I0 J-2     ; point K
N230 G01 X11 Y5 Z-1            ; point L
N240 G01 X5 Y5 Z-1             ; point B
N250 G01 Z0
N260 G00 G28                   ; X0 Y0
N270 M05
N280 M30
%