program kei_CO2_test

  use kei_CO2

  IMPLICIT NONE

  real(KIND=real_kind), dimension(imt,jmt) :: atm_pressure, wind_speed
  real(KIND=real_kind), dimension(imt,jmt) :: dic_in, alk, temp, salinity, PO4, SIO3
  real(KIND=real_kind), dimension(imt,jmt) :: flux, cell_depth, vel
  real(kind=dbl_kind) :: atm_CO2, dic_delta, dilution

  integer(kind=int_kind) :: i,ph_option,schmidt_option,piston_option,stat,days

  CHARACTER(len=9) :: cla

  CALL GET_COMMAND_ARGUMENT(1, value=cla)
  read(cla,*,iostat=stat)  schmidt_option
  CALL GET_COMMAND_ARGUMENT(2, value=cla)
  read(cla,*,iostat=stat)  piston_option

  CALL GET_COMMAND_ARGUMENT(3, value=cla)
  read(cla,*,iostat=stat)  wind_speed
  CALL GET_COMMAND_ARGUMENT(4, value=cla)
  read(cla,*,iostat=stat)  dic_in
  CALL GET_COMMAND_ARGUMENT(5, value=cla)
  read(cla,*,iostat=stat)  alk

  CALL GET_COMMAND_ARGUMENT(6, value=cla)
  read(cla,*,iostat=stat)  days

  CALL GET_COMMAND_ARGUMENT(7, value=cla)
  read(cla,*,iostat=stat)  dilution


  atm_pressure = 1.0  ! atm
  !wind_speed = 6.0    ! m/s
  atm_CO2 = 420.      ! ppm
  !dic_in = 3000.      ! microM (or, mmol/m3)
  !alk = 1500.         ! microEqv (essentially microM, or mmol/m3)
  temp = 24.          ! C
  salinity = 0.05     ! PSU
  PO4 = 0.005         ! mM
  SIO3 = salinity     ! mM - so 30 PSU would be 30 mmol ... just a hack
  !dilution = 0.0

  !print *, "initial dilution:              ", dilution
  dilution = dilution/24.0 ! dilution is per-day
  dilution = NINT(ABS(dilution) * 1000.0) / 1000.0 ! round to nearest thousandth


  !print *,'kei_CO2_test: ',wind_speed,dic_in,alk,days

  wind_speed = (wind_speed*100.0)**2  ! needs to be cm2/s2

  cell_depth = 5.0       ! m
  vel = 0.50

  do i=1,24*days ! run hourly

    call ecosys_set_sflux(atm_pressure,wind_speed,atm_CO2, &
                          dic_in,alk,temp,salinity,PO4, SIO3, cell_depth, vel,&
                          flux,schmidt_option,piston_option)

    dic_delta = flux(1,1) * 3600.0 / cell_depth(1,1)

    !print *, "Hour ------------- ", i
    !print *, "    Flux mmol/m2/s:        ", flux(1,1)
    !print *, "    Delta DIC mmol/m3/h:   ", dic_delta
    !print *, "    PH:                    ", PH_PREV(1,1)  ! this is a module 'save' variable
    !print *, "    DIC:                   ", dic_in(1,1) + dic_delta

    dic_in = dic_in + dic_delta
    !print *, "    dilution:              ", dilution
    !print *, "    DIC:                   ", dic_in(1,1)


    ! dilution - background DIC is ALK
    dic_in(1,1) = dic_in(1,1)*(1.0-dilution) + (alk(1,1))*dilution
    !print *, "    DIC diluted:           ", dic_in(1,1)

    print *, flux(1,1),",",dic_in,",",PH_PREV(1,1)

  enddo

end program kei_CO2_test

