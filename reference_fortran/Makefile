
FFLAGS := -g -O0 -fbacktrace -fbounds-check -ffpe-trap=invalid,overflow
FFLAGS2 := -g -O3 -fbounds-check -march=native -ffpe-trap=invalid,overflow


kei_CO2_test: kei_CO2.o kei_CO2_test.o
	gfortran -o kei_CO2_test.exe kei_CO2.o kei_CO2_test.o $(FFLAGS)

kei_CO2_test.o: kei_CO2.o
	gfortran -c $(FFLAGS) kei_CO2_test.f90

kei_CO2.o:
	gfortran -c $(FFLAGS) kei_CO2.f90


clean :
	rm -f *.o
	rm -f *.mod
	rm -f *.so
	rm -f -r kei_CO2_test.exe
