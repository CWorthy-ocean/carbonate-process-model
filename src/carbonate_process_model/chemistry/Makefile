# Builds the f2py extension wrapping reference_fortran/kei_CO2.f90's
# co2calc_row. Requires a Fortran compiler plus meson/ninja (see
# environment.yaml). _kei_co2.pyf pins imt/jmt to their compile-time
# value of 1 (see that file's header comment for why).

REFERENCE_FORTRAN := ../../../reference_fortran/kei_CO2.f90

f2py:
	python -m numpy.f2py -c _kei_co2.pyf $(REFERENCE_FORTRAN)

clean:
	rm -f _kei_co2_ext*.so
