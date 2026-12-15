module kei_CO2
  !-----------------------------------------------------------------------------
  !   Modified from kei_eco.f90, from keipy, Ben Saenz 2024-05-18
  !-----------------------------------------------------------------------------
  !use mod_phsolvers
  !use mod_chemconst, only: SETUP_API4PHTOT !(t_k, s, p_bar)


  IMPLICIT NONE

  Public

  Save

	integer, parameter :: &
			int_kind							= 4						, & ! integers are 4 bytes
      log_kind 							= kind(.true.), & ! logical kind
			real_kind							= 4						, & ! floats are 4 bytes in KPP
			dbl_kind							= 4								! doubles are set to 4 for KPP

  integer (kind=int_kind), parameter :: &
    imt = 1,  &   ! x (longitudinal) dimension of ecosys variables
    jmt = 1       ! y (latitudinal) dimension of ecosys variables

  REAL(KIND=dbl_kind), PARAMETER :: IFRAC = 0.0_dbl_kind

  !-----------------------------------------------------------------------------
  !   floating point constants used across ecosystem module
  !-----------------------------------------------------------------------------

  REAL(KIND=dbl_kind), PARAMETER :: &
       c1 = 1.0_dbl_kind,             &
       spd = 86400.0_dbl_kind,        & ! number of seconds in a day
       dps = c1 / spd,                & ! number of days in a second
       yps = c1 / (365_dbl_kind*spd), & ! number of years in a second
       c0 = 0.0_dbl_kind,             &
       c2 = 2.0_dbl_kind,              &
       c3 = 3.0_dbl_kind,              &
       c10 = 10.0_dbl_kind,            &
       p5 = 0.5_dbl_kind,              &
       c100 = 100.0_dbl_kind,        &
       c1000 = 1000.0_dbl_kind,        &
       rho_sw = 4.1_dbl_kind/3.996_dbl_kind,      & ! density of salt water (g/cm^3)
       T0_Kelvin = 273.15_dbl_kind

  !---------------------------------------------------------------------
  !     Temperature parameters
  !---------------------------------------------------------------------
  real(kind=dbl_kind), parameter :: &
       Tref = 30.0_dbl_kind, & ! reference temperature (C)
       Q_10 = 2.0_dbl_kind     ! factor for temperature dependence (non-dim)

  !-----------------------------------------------------------------------------
  !   The current setting of xacc, a tolerance critera, will result in co2star
  !   being accurate to 3 significant figures (xx.y). Making xacc bigger will
  !   result in faster convergence also, but this is not recommended (xacc of
  !   10**-9 drops precision to 2 significant figures).
  !-----------------------------------------------------------------------------

  REAL(KIND=dbl_kind), PARAMETER :: xacc = 1e-10_dbl_kind
  INTEGER(KIND=int_kind), PARAMETER :: maxit = 100

  !-----------------------------------------------------------------------------
  !   declarations for function coefficients & species concentrations
  !-----------------------------------------------------------------------------

  REAL(KIND=dbl_kind), DIMENSION(imt) :: &
       k0, k1, k2, kw, kb, ks, kf, k1p, k2p, k3p, ksi, ff, &
       bt, st, ft, dic, ta, pt, sit

  REAL(KIND=dbl_kind), DIMENSION(imt,jmt) :: &
       PH_PREV


  logical, dimension(imt,jmt) :: LAND_MASK = .true.


CONTAINS


      subroutine ecosys_set_sflux(ATM_PRESS,U10_SQR,atm_co2_const, &
                                  DIC,ALK,SST,SSS,PO4,SIO3,depth,vel,FLUX, &
                                  schmidt_option,piston_option)

!-----------------------------------------------------------------------
!     compute surface fluxes for ecosystem BGC tracers
!-----------------------------------------------------------------------

      !use time_management, only : thour00, nsteps_run, check_time_flag
      !use forcing_tools, only : update_forcing_data, interpolate_forcing
      !use constants, only : rho_sw, c1000, p5
      !use co2calc, only : co2calc_row
      !use global_reductions, only : broadcast_scalar
      !use registry, only : named_field_get, named_field_set

!-----------------------------------------------------------------------
!     argument declarations
!-----------------------------------------------------------------------

      real (kind=dbl_kind), dimension(imt,jmt), intent(in) :: &
        ATM_PRESS      & ! sea level atmospheric pressure (dyne/cm^2)
      , U10_SQR        & ! 10m wind speed squared (cm^2/s^2)
      , DIC            & ! dic microM
      , ALK            & ! alk microM
      , PO4            & ! alk mM
      , SIO3           & ! alk mM
      , SST            & ! sea surface temperature (C)
      , SSS            & ! sea surface salinity (psu)
      , vel            & ! sea surface velocity, used for estuaries/shallow calcs
      , depth            ! depth of cell (m)

      real(kind=dbl_kind) :: atm_co2_const

      real (kind=dbl_kind), dimension(imt,jmt), intent(out) :: &
       FLUX             ! gas flux of O2 or CO2 (nmol/cm^2/s)

      integer(kind=int_kind), intent(inout) :: schmidt_option,piston_option

!-----------------------------------------------------------------------
!     local parameters
!-----------------------------------------------------------------------

      real(kind=dbl_kind), parameter :: &
          a         = 6.97e-9_dbl_kind, & ! in s/cm, from a = 0.251 cm/hr s^2/m^2 in Wannikhof 2014
          phlo_init = 5.0_dbl_kind,   & ! low bound for ph for no prev soln
          phhi_init = 9.0_dbl_kind,   & ! high bound for ph for no prev soln
          del_ph    = 0.25_dbl_kind   ! delta-ph for prev soln
          !a         = 8.6e-9_dbl_kind,& ! a = 0.31 cm/hr s^2/m^2 in (s/cm)    -- older value
!-----------------------------------------------------------------------
!     local variable declarations
!-----------------------------------------------------------------------

      real (kind=dbl_kind), dimension(imt,jmt) :: &
        IFRAC_USED      & ! used ice fraction (m^2/m^2)
      , AP_USED         & ! used atmospheric pressure (atm)
      , XKW             & ! a * U10_SQR (cm/s)
      , XKW_ICE         & ! common portion of piston vel., a*(1-fice1)*u**2 (cm/s)
      , SCHMIDT_USED    & ! Schmidt no. of O2 or CO2 (non-dimensional)
      , PV              & ! piston velocity of O2 or CO2 (cm/s)
      , O2SAT_1atm      & ! O2 saturation @ 1 atm (mmol/m^3)
      , O2SAT_USED      & ! used O2 saturation (mmol/m^3)
      , XCO2            ! atmospheric CO2 (2D)

      real (kind=dbl_kind), dimension(imt) :: &
        PHLO_row        & ! lower bound for pH solver
      , PHHI_row        & ! upper bound for pH solver
      , PH_NEW          & ! computed PH from solver
      , CO2STAR_ROW     & ! CO2STAR from solver
      , DCO2STAR_ROW    & ! DCO2STAR from solver
      , pCO2SURF_ROW    & ! pCO2SURF from solver
      , DpCO2_ROW       ! DpCO2 from solver

      logical (kind=log_kind), dimension(imt) :: &
        MASK_row        ! mask for pH solver

      real (kind=dbl_kind) :: &
        U10         ! wind speed not squared

      integer (kind=int_kind) :: &
        j               ! 'latitudinal' index


!-----------------------------------------------------------------------

      !STF_MODULE = c0

!-----------------------------------------------------------------------

      IFRAC_USED = IFRAC

      XKW = a * U10_SQR
      U10 = SQRT(U10_SQR(1,1))/100.0_dbl_kind ! m/s

!-----------------------------------------------------------------------
!        convert ATM_PRESS to atm
!-----------------------------------------------------------------------

      AP_USED = ATM_PRESS ! atm

!-----------------------------------------------------------------------
!     Compute XKW_ICE. XKW is zero over land, so XKW_ICE is too.
!-----------------------------------------------------------------------

      XKW_ICE = XKW
      where (IFRAC_USED > c0 .and. IFRAC_USED < c1)
         XKW_ICE = (c1 - IFRAC_USED) * XKW_ICE
      endwhere
      where (IFRAC_USED >= c1)
         XKW_ICE = c0
      endwhere

!-----------------------------------------------------------------------
!     compute O2 flux
!-----------------------------------------------------------------------

!       if (lflux_gas_o2) then
!          SCHMIDT_USED = SCHMIDT_O2(SST)
!          SCHMIDT_O2_tavg = SCHMIDT_USED
!          O2SAT_1atm = O2SAT(SST,SSS)
!          where (LAND_MASK)
!             PV = XKW_ICE * sqrt(660.0_dbl_kind / SCHMIDT_USED)
!             O2SAT_USED = AP_USED * O2SAT_1atm
!             O2SAT_tavg = O2SAT_USED
!             FLUX = PV * (O2SAT_USED - SURF_VALS(:,:,o2_ind))
!             STF_MODULE(:,:,o2_ind) = FLUX
!             FG_O2_tavg = FLUX
!             PV_O2_tavg = PV
!          else where
!             O2SAT_tavg = c0
!             FG_O2_tavg = c0
!             PV_O2_tavg = c0
!          endwhere
!       endif

!-----------------------------------------------------------------------
!     Set XCO2
!-----------------------------------------------------------------------

!      select case (atm_co2_iopt)
!      case (atm_co2_iopt_const)
        XCO2 = atm_co2_const
!      case (atm_co2_iopt_model)
!        call named_field_get(atm_co2_nf_ind, XCO2)
!      end select

!-----------------------------------------------------------------------
!     compute CO2 flux, computing disequilibrium one row at a time
!-----------------------------------------------------------------------

      ! below 10 lines -------------------
      ! This is not used anymore - equivalent code is in aed_gas_piston_velocity
      ! and we are assuming no ice cover.  -Ben, 2025-01-29

!       !if (lflux_gas_co2) then
!          SCHMIDT_USED = SCHMIDT_CO2(SST)
!          !print *,'schmidt default:',SCHMIDT_USED
!          !SCHMIDT_CO2_tavg = SCHMIDT_USED
!          where (LAND_MASK)
!             PV = XKW_ICE * sqrt(660.0_dbl_kind / SCHMIDT_USED)
!          else where
!             PV = c0
!          endwhere
!

         !print *,'PV default: ',PV
         !if (schmidt_option > 0 .and. piston_option > 0) then
            ! schmid options to use


            !schmidt_option = 0
            !piston_option = 2
            PV = aed_gas_piston_velocity(10.0,  &! wshgt - wind speed height
                                         U10,   &
                                         SST(1,1),SSS(1,1), &
                                         vel(1,1),    &! current speed
                                         depth(1,1),    &! depth
                                         100.,   &! lake area, won't be used
                                         schmidt_option,piston_option)
            PV = PV * 100.0_dbl_kind ! m/s -> cm/s
            !print *,'PV aed: ',PV
         !endif

         !PV_CO2_tavg = PV

         do j = 1,jmt
            where (PH_PREV(:,j) /= c0)
               PHLO_row = PH_PREV(:,j) - del_ph
               PHHI_row = PH_PREV(:,j) + del_ph
            else where
               PHLO_row = 4.  !phlo_init
               PHHI_row = 10. !phhi_init
            endwhere

            call co2calc_row(LAND_MASK(:,j), SST(:,j), SSS(:,j), &
                 DIC, ALK, &
                 PO4, SIO3, &
                 PHLO_row, PHHI_row, PH_NEW, XCO2(:,j), &
                 AP_USED(:,j), CO2STAR_ROW, &
                 DCO2STAR_ROW, pCO2SURF_ROW, DpCO2_ROW)

            PH_PREV(:,j) = PH_NEW

            ! diagnostic vars
!            PH_tavg(:,j) = PH_NEW
!             CO2STAR_tavg(:,j)  = CO2STAR_ROW
!             DCO2STAR_tavg(:,j) = DCO2STAR_ROW
!             pCO2SURF_tavg(:,j) = pCO2SURF_ROW
!             DpCO2_tavg(:,j)    = DpCO2_ROW

            ! divide by 100. to convert from nm/cm2/s to mmol/m2/s
            FLUX(:,j) = PV(:,j) * DCO2STAR_ROW / 100.

         enddo

!-----------------------------------------------------------------------
!        set air-sea co2 gas flux named field, converting units from
!        nmol/cm^2/s (positive down) to kg CO2/m^2/s (positive down)
!-----------------------------------------------------------------------
         !call named_field_set(sflux_co2_nf_ind, 44.0e-8_dbl_kind * FLUX)

      !endif


!-----------------------------------------------------------------------

      end subroutine ecosys_set_sflux

  !***********************************************************************

  SUBROUTINE co2calc_row(mask, t, s, dic_in, ta_in, pt_in, sit_in, &
       phlo, phhi, ph, xco2_in, atmpres, co2star, dco2star, pCO2surf, dpco2)

    !---------------------------------------------------------------------------
    !   SUBROUTINE CO2CALC
    !
    !   PURPOSE : Calculate delta co2*, etc. from total alkalinity, total CO2,
    !             temp, salinity (s), etc.
    !---------------------------------------------------------------------------

    ! USE constants, ONLY : c0, c1, c10, c1000, rho_sw, T0_Kelvin

    !---------------------------------------------------------------------------
    !   input arguments
    !---------------------------------------------------------------------------

    LOGICAL(KIND=log_kind), DIMENSION(imt), INTENT(IN) :: mask
    REAL(KIND=dbl_kind), DIMENSION(imt), INTENT(IN) :: &
         t,        & ! temperature (degrees C)
         s,        & ! salinity (PSU)
         dic_in,   & ! total inorganic carbon (mmol/m^3)
         ta_in,    & ! total alkalinity (meq/m^3)
         pt_in,    & ! inorganic phosphate (mmol/m^3)
         sit_in,   & ! inorganic silicate (mmol/m^3)
         phlo,     & ! lower limit of pH range
         phhi,     & ! upper limit of pH range
         xco2_in,  & ! atmospheric mole fraction CO2 in dry air (ppmv)
         atmpres     ! atmospheric pressure (atmosphere)
    !integer(kind=int_kind), intent(in) :: ph_option

    !---------------------------------------------------------------------------
    !   output arguments
    !---------------------------------------------------------------------------

    REAL(KIND=dbl_kind), DIMENSION(imt), INTENT(OUT) :: &
         ph,       & ! computed ph values, for initial guess on next time step
         co2star,  & ! CO2*water (mmol/m^3)
         dco2star, & ! delta CO2 (mmol/m^3)
         pco2surf, & ! oceanic pCO2 (ppmv)
         dpco2       ! Delta pCO2, i.e, pCO2ocn - pCO2atm (ppmv)

    !---------------------------------------------------------------------------
    !   local variable declarations
    !---------------------------------------------------------------------------

    INTEGER(KIND=int_kind) :: i

    REAL(KIND=dbl_kind) :: &
         mass_to_vol,  & ! (mol/kg) -> (mmol/m^3)
         vol_to_mass,  & ! (mmol/m^3) -> (mol/kg)
         tk,           & ! temperature (K)
         is,           & ! ionic strength
         scl,          & ! chlorinity
         co2starair,   & ! co2star saturation
         tk100, tk1002, invtk, dlogtk, is2, sqrtis, &
         s2, sqrts, s15, htotal2

    REAL(KIND=8) :: htotal_solvesaphe, p_hini_dble, p_val_dble

    REAL(KIND=dbl_kind), DIMENSION(imt) :: &
         xco2,         & ! atmospheric CO2 (atm)
         htotal,       & ! free concentration of H ion
         x1, x2          ! bounds on htotal for solver

    !---------------------------------------------------------------------------
    !   check for existence of ocean points
    !---------------------------------------------------------------------------

    IF (COUNT(mask) == 0) THEN
       ph          = c0
       co2star     = c0
       dco2star    = c0
       pCO2surf    = c0
       dpCO2       = c0
       RETURN
    END IF

    !---------------------------------------------------------------------------
    !   set unit conversion factors
    !---------------------------------------------------------------------------

    ! changed for use with tracers in mmol/m^3
    !mass_to_vol = 1.0e3_dbl_kind * rho_sw
    mass_to_vol = 1.0e6_dbl_kind * rho_sw
    vol_to_mass = c1 / mass_to_vol

    !---------------------------------------------------------------------------
    !   convert tracer units to per mass & xco2 from uatm to atm
    !---------------------------------------------------------------------------

    DO i = 1,imt
       IF (mask(i)) THEN
          dic(i)  = dic_in(i)  * vol_to_mass
          ta(i)   = ta_in(i)   * vol_to_mass
          pt(i)   = pt_in(i)   * vol_to_mass
          sit(i)  = sit_in(i)  * vol_to_mass
          xco2(i) = xco2_in(i) * 1e-6_dbl_kind

          !---------------------------------------------------------------------
          !   Calculate all constants needed to convert between various
          !   measured carbon species. References for each equation are
          !   noted in the code.  Once calculated, the constants are stored
          !   and passed in the common block "const". The original version
          !   of this code was based on the code by Dickson in Version 2 of
          !   "Handbook of Methods for the Analysis of the Various Parameters
          !   of the Carbon Dioxide System in Seawater", DOE, 1994 (SOP No. 3,
          !   p25-26).
          !   Derive simple terms used more than once
          !---------------------------------------------------------------------

          tk       = T0_Kelvin + t(i)
          tk100    = tk * 1e-2_dbl_kind
          tk1002   = tk100 * tk100
          invtk    = c1 / tk
          dlogtk   = LOG(tk)

          is       = 19.924 * s(i) / (c1000 - 1.005 * s(i))
          is2      = is * is
          sqrtis   = SQRT(is)
          sqrts    = SQRT(s(i))
          s15      = s(i) ** 1.5
          s2       = s(i) ** 2
          scl      = s(i) / 1.80655

          !---------------------------------------------------------------------
          !   f = k0(1-pH2O)*correction term for non-ideality
          !   Weiss & Price (1980, Mar. Chem., 8, 347-359;
          !                 Eq 13 with table 6 values)
          !---------------------------------------------------------------------

          ff(i) = EXP(-162.8301 + 218.2968/tk100 + 90.9241*LOG(tk100) - &
               1.47696*tk1002 + s(i)*(.025695 - .025225*tk100 + &
               0.0049867*tk1002))

          !---------------------------------------------------------------------
          !   K0 from Weiss 1974
          !---------------------------------------------------------------------

          k0(i) = EXP(93.4517/tk100 - 60.2409 + 23.3585*LOG(tk100) + &
               s(i)*(.023517 - 0.023656 * tk100 + 0.0047036 * tk1002))

          !---------------------------------------------------------------------
          !   k1 = [H][HCO3]/[H2CO3]
          !   k2 = [H][CO3]/[HCO3]
          !   Lueker, Dickson & Keeling (2000): Mehrbach et al. data refit
          !   directly on the total pH scale -- MARBL's own choice, and
          !   PyCO2SYS's default (opt_k_carbonic=10). Matches
          !   kei_co2_python.py's _equilibrium_constants exactly.
          !---------------------------------------------------------------------

          k1(i) = 10**(-1*(3633.86*invtk - 61.2172 + 9.6777*dlogtk - &
               0.011555*s(i) + 0.0001152*s2))

          k2(i) = 10**(-1*(471.78*invtk + 25.929 - 3.16967*dlogtk - &
               0.01781*s(i) + 0.0001122*s2))

          !---------------------------------------------------------------------
          !   kb = [H][BO2]/[HBO2]
          !   Millero p.669 (1995) using data from Dickson (1990)
          !---------------------------------------------------------------------

          kb(i) = EXP((-8966.90 - 2890.53*sqrts - 77.942*s(i) + &
               1.728*s15 - 0.0996*s2)*invtk + &
               (148.0248 + 137.1942*sqrts + 1.62142*s(i)) + &
               (-24.4344 - 25.085*sqrts - 0.2474*s(i)) * &
               dlogtk + 0.053105*sqrts*tk)

          !---------------------------------------------------------------------
          !   k1p = [H][H2PO4]/[H3PO4]
          !   DOE(1994) eq 7.2.20 with footnote using data from Millero (1974)
          !---------------------------------------------------------------------

          k1p(i) = EXP(-4576.752*invtk + 115.525 - 18.453 * dlogtk + &
               (-106.736*invtk + 0.69171) * sqrts + &
               (-0.65643*invtk - 0.01844) * s(i))

          !---------------------------------------------------------------------
          !   k2p = [H][HPO4]/[H2PO4]
          !   DOE(1994) eq 7.2.23 with footnote using data from Millero (1974))
          !---------------------------------------------------------------------

          k2p(i) = EXP(-8814.715*invtk + 172.0883 - 27.927 * dlogtk + &
               (-160.340*invtk + 1.3566) * sqrts + &
               (0.37335*invtk - 0.05778) * s(i))

          !---------------------------------------------------------------------
          !   k3p = [H][PO4]/[HPO4]
          !   DOE(1994) eq 7.2.26 with footnote using data from Millero (1974)
          !---------------------------------------------------------------------

          k3p(i) = EXP(-3070.75*invtk - 18.141 +  &
               (17.27039*invtk + 2.81197) * sqrts + &
               (-44.99486*invtk - 0.09984) * s(i))

          !---------------------------------------------------------------------
          !   ksi = [H][SiO(OH)3]/[Si(OH)4]
          !   Millero p.671 (1995) using data from Yao and Millero (1995)
          !---------------------------------------------------------------------

          ksi(i) = EXP(-8904.2*invtk + 117.385 - 19.334 * dlogtk + &
               (-458.79*invtk + 3.5913) * sqrtis + &
               (188.74*invtk - 1.5998) * is + &
               (-12.1652*invtk + 0.07871) * is2 + &
               LOG(1.0-0.001005*s(i)))

          !---------------------------------------------------------------------
          !   kw = [H][OH]
          !   Millero p.670 (1995) using composite data
          !---------------------------------------------------------------------

          kw(i) = EXP(-13847.26*invtk + 148.9652 - 23.6521 * dlogtk + &
               (118.67*invtk - 5.977 + 1.0495 * dlogtk) * &
               sqrts - 0.01615 * s(i))

          !---------------------------------------------------------------------
          !   ks = [H][SO4]/[HSO4]
          !   Dickson (1990, J. chem. Thermodynamics 22, 113)
          !---------------------------------------------------------------------

          ks(i) = EXP(-4276.1*invtk + 141.328 - 23.093*dlogtk + &
               (-13856*invtk + 324.57 - 47.986*dlogtk) * &
               sqrtis + &
               (35474*invtk - 771.54 + 114.723*dlogtk) * is - &
               2698*invtk*is**1.5 + 1776*invtk*is2 + &
               LOG(1.0 - 0.001005*s(i)))

          !---------------------------------------------------------------------
          !   kf = [H][F]/[HF]
          !   Dickson and Riley (1979) -- change pH scale to total
          !---------------------------------------------------------------------

          kf(i) = EXP(1590.2*invtk - 12.641 + 1.525*sqrtis + &
               LOG(1.0 - 0.001005*s(i)) +  &
               LOG(1.0 + (0.1400/96.062)*(scl)/ks(i)))

          !---------------------------------------------------------------------
          !   Calculate concentrations for borate, sulfate, and fluoride
          !   bt : Uppstrom (1974)
          !   st : Morris & Riley (1966)
          !   ft : Riley (1965)
          !---------------------------------------------------------------------

          bt(i) = 0.000232 * scl/10.811
          st(i) = 0.14 * scl/96.062
          ft(i) = 0.000067 * scl/18.9984

          x1(i) = c10 ** (-phhi(i))
          x2(i) = c10 ** (-phlo(i))

       END IF ! if mask
    END DO ! i loop

    !---------------------------------------------------------------------------
    !   If DIC and TA are known then either a root finding or iterative
    !   method must be used to calculate htotal. In this case we use
    !   the Newton-Raphson "safe" method taken from "Numerical Recipes"
    !   (function "rtsafe.f" with error trapping removed).
    !
    !   As currently set, this procedure iterates about 12 times. The
    !   x1 and x2 values set below will accomodate ANY oceanographic
    !   values. If an initial guess of the pH is known, then the
    !   number of iterations can be reduced to about 5 by narrowing
    !   the gap between x1 and x2. It is recommended that the first
    !   few time steps be run with x1 and x2 set as below. After that,
    !   set x1 and x2 to the previous value of the pH +/- ~0.5.
    !---------------------------------------------------------------------------

!     if (ph_option==1) then
!         p_hini_dble = x1(1)
!         p_val_dble = 0.0
!
!         !print *,'vars',ta(1),dic(1),0.005*vol_to_mass,st(1),ft(1)
!         CALL SETUP_API4PHTOT(DBLE(t(1))+273.15, DBLE(s(1)), 0.0_8)
!         htotal_solvesaphe = SOLVE_AT_GENERAL(DBLE(ta(1)),  &!p_alktot - mol/kg
!                               DBLE(dic(1)),  &!p_dictot - mol/kg
!                               DBLE(bt(1)),  &!p_bortot - mol/kg
!                               DBLE(0.005*vol_to_mass),  &!p_po4tot - mol/kg
!                               DBLE(0.05*vol_to_mass),   &!p_siltot - mol/kg
!                               DBLE(0.005*vol_to_mass),  &!p_nh4tot - mol/kg
!                               DBLE(0.0005*vol_to_mass), &!p_h2stot - mol/kg
!                               DBLE(st(1)),  &!p_so4tot - mol/kg
!                               DBLE(ft(1)) )!,  &!p_flutot - mol/kg
!                               !p_hini_dble,  &!p_hini - ? [H+]
!                               !p_val_dble  )!p_val
!
!         !print *,'SolveSAPHE-r2 iter results:', x1(1), x2(1), htotal_solvesaphe!, p_val_dble
!         htotal = htotal_solvesaphe
!     else

        CALL drtsafe_row(mask, x1, x2, xacc, htotal)
        !print *,'drtsafe_row iter results:', x1(1), x2(1), htotal(1)
!    endif

    !---------------------------------------------------------------------------
    !   Calculate [CO2*] as defined in DOE Methods Handbook 1994 Ver.2,
    !   ORNL/CDIAC-74, Dickson and Goyet, eds. (Ch 2 p 10, Eq A.49)
    !---------------------------------------------------------------------------

    DO i = 1,imt
       IF (mask(i)) THEN

          htotal2 = htotal(i) ** 2
          co2star(i) = dic(i) * htotal2 / &
               (htotal2 + k1(i)*htotal(i) + k1(i)*k2(i))
          co2starair = xco2(i) * ff(i) * atmpres(i)
          dco2star(i) = co2starair - co2star(i)
          ph(i) = -LOG10(htotal(i))

          !---------------------------------------------------------------------
          !   Add two output arguments for storing pCO2surf
          !   Should we be using K0 or ff for the solubility here?
          !---------------------------------------------------------------------

          pCO2surf(i) = co2star(i) / ff(i)
          dpCO2(i)    = pCO2surf(i) - xco2(i) * atmpres(i)

          !---------------------------------------------------------------------
          !   Convert units of output arguments
          !   Note: pCO2surf and dpCO2 are calculated in atm above.
          !---------------------------------------------------------------------

          co2star(i)  = co2star(i) * mass_to_vol
          dco2star(i) = dco2star(i) * mass_to_vol

          pCO2surf(i) = pCO2surf(i) * 1e6_dbl_kind
          dpCO2(i)    = dpCO2(i) * 1e6_dbl_kind

       ELSE ! if mask

          ph(i)       = c0
          co2star(i)  = c0
          dco2star(i) = c0
          pCO2surf(i) = c0
          dpCO2(i)    = c0

       END IF ! if mask
    END DO ! i loop

  END SUBROUTINE co2calc_row

  !*****************************************************************************

  SUBROUTINE talk_row(mask, x, fn, df)

    !---------------------------------------------------------------------------
    !   This routine computes TA as a function of DIC, htotal and constants.
    !   It also calculates the derivative of this function with respect to
    !   htotal. It is used in the iterative solution for htotal. In the call
    !   "x" is the input value for htotal, "fn" is the calculated value for
    !   TA and "df" is the value for dTA/dhtotal.
    !---------------------------------------------------------------------------

    !USE constants, ONLY : c1, c2, c3

    !---------------------------------------------------------------------------
    !   input arguments
    !---------------------------------------------------------------------------

    LOGICAL(KIND=log_kind), DIMENSION(imt), INTENT(IN) :: mask
    REAL(KIND=dbl_kind), DIMENSION(imt), INTENT(IN) :: x

    !---------------------------------------------------------------------------
    !   output arguments
    !---------------------------------------------------------------------------

    REAL(KIND=dbl_kind), DIMENSION(imt), INTENT(OUT) :: fn, df

    !---------------------------------------------------------------------------
    !   local variable declarations
    !---------------------------------------------------------------------------

    INTEGER(KIND=int_kind) :: i

    REAL(KIND=dbl_kind) :: &
         x1, x2, x3, k12, k12p, k123p, a, a2, da, b, b2, db, c

    !---------------------------------------------------------------------------

    DO i = 1,imt
       IF (mask(i)) THEN
          x1 = x(i)
          x2 = x1 * x1
          x3 = x2 * x1
          k12 = k1(i) * k2(i)
          k12p = k1p(i) * k2p(i)
          k123p = k12p * k3p(i)
          a = x3 + k1p(i) * x2 + k12p * x1 + k123p
          a2 = a * a
          da = c3 * x2 + c2 * k1p(i) * x1 + k12p
          b = x2 + k1(i) * x1 + k12
          b2 = b * b
          db = c2 * x1 + k1(i)
          c = c1 + st(i)/ks(i)

          !---------------------------------------------------------------------
          !   fn = hco3+co3+borate+oh+hpo4+2*po4+silicate-hfree-hso4-hf-h3po4-ta
          !---------------------------------------------------------------------

          fn(i) = k1(i) * x1 * dic(i)/b + &
               c2 * dic(i) * k12/b + &
               bt(i)/(c1 + x1/kb(i)) + &
               kw(i)/x1 + &
               pt(i) * k12p * x1/a + &
               c2 * pt(i) * k123p/a + &
               sit(i)/(c1 + x1/ksi(i)) - &
               x1/c - &
               st(i)/(c1 + ks(i)/x1/c) - &
               ft(i)/(c1 + kf(i)/x1) - &
               pt(i) * x3/a - &
               ta(i)

          !---------------------------------------------------------------------
          !   df = d(fn)/dx
          !---------------------------------------------------------------------

          df(i) = ((k1(i)*dic(i)*b) - k1(i)*x1*dic(i)*db)/b2 - &
               c2 * dic(i) * k12 * db/b2 - &
               bt(i)/kb(i)/(c1+x1/kb(i)) ** 2 - &
               kw(i)/x2 + &
               (pt(i) * k12p * (a - x1 * da))/a2 - &
               c2 * pt(i) * k123p * da/a2 - &
               sit(i)/ksi(i)/(c1+x1/ksi(i)) ** 2 - &
               c1/c + &
               st(i) * (c1 + ks(i)/x1/c)**(-2) * (ks(i)/c/x2) + &
               ft(i) * (c1 + kf(i)/x1)**(-2) * kf(i)/x2 - &
               pt(i) * x2 * (c3 * a - x1 * da)/a2

       END IF ! if mask
    END DO ! i loop

  END SUBROUTINE talk_row

  !*****************************************************************************

  SUBROUTINE drtsafe_row(mask_in, x1, x2, xacc, soln)

    !---------------------------------------------------------------------------
    !   Vectorized version of drtsafe, which was a modified version of
    !      Numerical Recipes algorithm.
    !   Keith Lindsay, Oct 1999
    !
    !   Algorithm comment :
    !      Iteration from Newton's method is used unless it leaves
    !      bracketing interval or the dx is > 0.5 the previous dx.
    !      In that case, bisection method is used.
    !---------------------------------------------------------------------------

    !USE constants, ONLY : c0, c2
    !USE shr_sys_mod, ONLY : shr_sys_abort

    !---------------------------------------------------------------------------
    !   input arguments
    !---------------------------------------------------------------------------

    LOGICAL(KIND=log_kind), DIMENSION(imt), INTENT(IN) :: mask_in
    REAL(KIND=dbl_kind), DIMENSION(imt), INTENT(IN) :: x1, x2
    REAL(KIND=dbl_kind), INTENT(IN) :: xacc

    !---------------------------------------------------------------------------
    !   output arguments
    !---------------------------------------------------------------------------

    REAL(KIND=dbl_kind), DIMENSION(imt), INTENT(OUT) :: soln

    !---------------------------------------------------------------------------
    !   local variable declarations
    !---------------------------------------------------------------------------

    LOGICAL(KIND=log_kind) :: leave_bracket, dx_decrease
    LOGICAL(KIND=log_kind), DIMENSION(imt) :: mask
    INTEGER(KIND=int_kind) ::  i, it
    REAL(KIND=dbl_kind) :: temp
    REAL(KIND=dbl_kind), DIMENSION(imt) :: xlo, xhi, flo, fhi, f, df, dxold, dx

    !---------------------------------------------------------------------------
    !   bracket root at each location and set up first iteration
    !---------------------------------------------------------------------------

    mask = mask_in

    CALL talk_row(mask, x1, flo, df)
    CALL talk_row(mask, x2, fhi, df)

    DO i = 1,imt
       IF (mask(i)) THEN
          IF (flo(i) .LT. c0) THEN
             xlo(i) = x1(i)
             xhi(i) = x2(i)
          ELSE
             xlo(i) = x2(i)
             xhi(i) = x1(i)
             temp = flo(i)
             flo(i) = fhi(i)
             fhi(i) = temp
          END IF
          soln(i) = 0.5 * (xlo(i) + xhi(i))
          dxold(i) = ABS(xlo(i) - xhi(i))
          dx(i) = dxold(i)
       END IF
    END DO

    CALL talk_row(mask, soln, f, df)

    !---------------------------------------------------------------------------
    !   perform iterations, zeroing mask when a location has converged
    !---------------------------------------------------------------------------

    DO it = 1,maxit
       DO i = 1,imt
          IF (mask(i)) THEN
             leave_bracket = ((soln(i)-xhi(i))*df(i)-f(i)) * &
                  ((soln(i)-xlo(i))*df(i)-f(i)) .GE. 0
             dx_decrease = ABS(c2 * f(i)) .LE. ABS(dxold(i) * df(i))
             IF (leave_bracket .OR. .NOT. dx_decrease) THEN
                dxold(i) = dx(i)
                dx(i) = 0.5 * (xhi(i) - xlo(i))
                soln(i) = xlo(i) + dx(i)
                IF (xlo(i) .EQ. soln(i)) mask(i) = .FALSE.
             ELSE
                dxold(i) = dx(i)
                dx(i) = -f(i) / df(i)
                temp = soln(i)
                soln(i) = soln(i) + dx(i)
                IF (temp .EQ. soln(i)) mask(i) = .FALSE.
             END IF
             IF (ABS(dx(i)) .LT. xacc) mask(i) = .FALSE.
          END IF
       END DO

       IF (.NOT. ANY(mask)) RETURN

       CALL talk_row(mask, soln, f, df)

       DO i = 1,imt
          IF (mask(i)) THEN
             IF (f(i) .LT. c0) THEN
                xlo(i) = soln(i)
                flo(i) = f(i)
             ELSE
                xhi(i) = soln(i)
                fhi(i) = f(i)
             END IF
          END IF
       END DO

    END DO ! iteration loop

    print *, 'lack of convergence in drtsafe_row, exiting'
    CALL exit(0)

  END SUBROUTINE drtsafe_row

  !*****************************************************************************

      function SCHMIDT_O2(SST)

!-----------------------------------------------------------------------
!     Compute Schmidt number of O2 in seawater as function of SST.
!
!     ref : Keeling et al, Global Biogeochem. Cycles, Vol. 12,
!     No. 1, pp. 141-163, March 1998
!-----------------------------------------------------------------------

!-----------------------------------------------------------------------
!     result & argument declarations
!-----------------------------------------------------------------------

      real(kind=dbl_kind), dimension(imt,jmt) :: SCHMIDT_O2

      real(kind=dbl_kind), dimension(imt,jmt), intent(in) :: SST

!-----------------------------------------------------------------------
!     coefficients in expansion
!-----------------------------------------------------------------------

      real(kind=dbl_kind), parameter :: &
        a = 1638.0_dbl_kind &
      , b = 81.83_dbl_kind &
      , c = 1.483_dbl_kind &
      , d = 0.008004_dbl_kind

!-----------------------------------------------------------------------

      SCHMIDT_O2 = a + SST * (-b + SST * (c + SST * (-d)))

!-----------------------------------------------------------------------

      end function SCHMIDT_O2

  !***********************************************************************

      function O2SAT(SST, SSS)

!-----------------------------------------------------------------------
!     Computes oxygen saturation concentration at 1 atm total pressure
!     in mol/m^3 given the temperature (t, in deg C) and the salinity (s,
!     in permil).
!
!     FROM GARCIA AND GORDON (1992), LIMNOLOGY and OCEANOGRAPHY.
!     THE FORMULA USED IS FROM PAGE 1310, EQUATION (8).
!
!     *** NOTE: THE "A_3*TS^2" TERM (IN THE PAPER) IS INCORRECT. ***
!     *** IT SHOULDN'T BE THERE.                                ***
!
!     O2SAT IS DEFINED BETWEEN T(freezing) <= T <= 40(deg C) AND
!     0 permil <= S <= 42 permil
!     CHECK VALUE:  T = 10.0 deg C, S = 35.0 permil,
!     O2SAT = 282.015 mmol/m^3
!-----------------------------------------------------------------------

      !use constants, only : T0_Kelvin

!-----------------------------------------------------------------------
!     result & argument declarations
!-----------------------------------------------------------------------

      real(kind=dbl_kind), dimension(imt,jmt) :: O2SAT

      real(kind=dbl_kind), dimension(imt,jmt), intent(in) :: &
        SST    & ! sea surface temperature (C)
      , SSS    ! sea surface salinity (psu)

!-----------------------------------------------------------------------
!     local variables
!-----------------------------------------------------------------------

      real(kind=dbl_kind), dimension(imt,jmt) :: TS

!-----------------------------------------------------------------------
!     coefficients in expansion
!-----------------------------------------------------------------------

      real(kind=dbl_kind), parameter :: &
        a_0 = 2.00907_dbl_kind &
      , a_1 = 3.22014_dbl_kind &
      , a_2 = 4.05010_dbl_kind &
      , a_3 = 4.94457_dbl_kind &
      , a_4 = -2.56847E-1_dbl_kind &
      , a_5 = 3.88767_dbl_kind &
      , b_0 = -6.24523E-3_dbl_kind &
      , b_1 = -7.37614E-3_dbl_kind &
      , b_2 = -1.03410E-2_dbl_kind &
      , b_3 = -8.17083E-3_dbl_kind &
      , c_0 = -4.88682E-7_dbl_kind

!-----------------------------------------------------------------------

      TS = LOG( ((T0_Kelvin+25.0_dbl_kind) - SST) / (T0_Kelvin + SST) )

      O2SAT = EXP(a_0+TS*(a_1+TS*(a_2+TS*(a_3+TS*(a_4+TS*a_5)))) + &
        SSS*( (b_0+TS*(b_1+TS*(b_2+TS*b_3))) + SSS*c_0 ))

!---------------------------------------------------------------------------
!   Convert from ml/l to mmol/m^3
!---------------------------------------------------------------------------

      O2SAT = O2SAT / 0.0223916_dbl_kind

!-----------------------------------------------------------------------

      end function O2SAT

  !***********************************************************************

      function SCHMIDT_CO2(SST)

!-----------------------------------------------------------------------
!     Compute Schmidt number of CO2 in seawater as function of SST.
!
!     ref : Wanninkhof, J. Geophys. Res, Vol. 97, No. C5,
!     pp. 7373-7382, May 15, 1992
!-----------------------------------------------------------------------

!-----------------------------------------------------------------------
!     result & argument declarations
!-----------------------------------------------------------------------

      real(kind=dbl_kind), dimension(imt,jmt) :: SCHMIDT_CO2

      real(kind=dbl_kind), dimension(imt,jmt), intent(in) :: SST

!-----------------------------------------------------------------------
!     coefficients in expansion
!-----------------------------------------------------------------------

      real(kind=dbl_kind), parameter :: &
        a = 2073.1_dbl_kind &
      , b = 125.62_dbl_kind &
      , c = 3.6276_dbl_kind &
      , d = 0.043219_dbl_kind

!-----------------------------------------------------------------------

      SCHMIDT_CO2 = a + SST * (-b + SST * (c + SST * (-d)))

!-----------------------------------------------------------------------

      end function SCHMIDT_CO2




!###############################################################################
FUNCTION aed_gas_piston_velocity(wshgt,wind,tem,sal,vel,depth,LA,schmidt_model,piston_model)
!-------------------------------------------------------------------------------
! Atmospheric-surface water exchange piston velocity for O2, CO2, N2O, CH4 etc
!-------------------------------------------------------------------------------
!ARGUMENTS
   real(kind=dbl_kind)                      :: aed_gas_piston_velocity
   real(kind=dbl_kind),INTENT(IN)           :: wshgt,wind
   real(kind=dbl_kind),INTENT(IN)           :: tem,sal
   real(kind=dbl_kind),INTENT(IN),OPTIONAL  :: vel,depth
   real(kind=dbl_kind),INTENT(IN),OPTIONAL  :: LA
   INTEGER(KIND=int_kind), INTENT(IN),OPTIONAL  :: schmidt_model, piston_model


!LOCALS
   ! Temporary variables
   real(kind=dbl_kind) :: schmidt,k_wind,k_flow,temp,salt,hgtCorrx,a,x,windsp,vel_l
   INTEGER(KIND=int_kind)  :: schmidt_model_l,piston_model_l
   ! Parameters
   real(kind=dbl_kind),PARAMETER :: roughlength = 0.000114  ! momn roughness length (m)
!
!-------------------------------------------------------------------------------
!BEGIN
   k_wind = 0.0_dbl_kind  ! default to zero

   !-----------------------------------------------
   ! Decide on models to apply
   schmidt_model_l = 2 ! default
   IF (PRESENT(schmidt_model)) schmidt_model_l = schmidt_model
   piston_model_l  = 1 ! default
   IF (PRESENT(piston_model)) piston_model_l = piston_model
   vel_l = 0.0_dbl_kind
   IF (PRESENT(vel)) vel_l = vel

   ! These parameterizations assume 10m windspeed, and must be scaled by hgtCorrx
   ! Adjust the windspeed if the sensor height is not 10m
   hgtCorrx =  LOG(10.00 / roughLength) / LOG(wshgt / roughLength)
   windsp = wind * hgtCorrx

   !-----------------------------------------------
   ! Compute k_wind
   !IF (PRESENT(LA)) THEN

      ! New option for the calculation of k_wind. Note that this has a
      ! "lake area" (LA) variable included in it.

      ! Valchon & Prairie 2013: The ecosystem size and shape dependence of
      !           gas transfer velocity versus wind speed relationships in lakes
      ! k600 = 2.51 (±0.99) + 1.48 (±0.34) · U10 + 0.39 (±0.08) · U10 · log10 LA

   !   k_wind = 2.51 + 1.48*windsp  +  0.39*windsp*log10(LA)

   !ELSE
      temp=tem
      salt=sal
      IF (temp < 0.0) temp = 0.0;   IF (temp > 38.0) temp = 38.0
      IF (salt < 0.0) salt = 0.0;   IF (salt > 75.0) salt = 75.0

      ! Schmidt, Sc
      ! control value : Sc = 590 at 20°C and 35 psu
      schmidt = 590.

      SELECT CASE (schmidt_model_l)
      CASE (0)
         ! seawater CO2 - Wanninkhof 1992
         schmidt = 2073.1 + temp * (-125.62 + temp * (3.6276 + temp * (-0.043219)))
      CASE (1)
         ! seems to match the seawater O2 curve in Wanninkhof 1992
         schmidt = (0.9 + 0.1*salt/35.0)*(1953.4+temp*(-128.0+temp*(3.9918-temp*0.050091)))
      CASE (2)
         ! Wanninkhof 1992 CO2 scaled by salinity?
         schmidt = (0.9 + salt/350.0)
         schmidt = schmidt * (2073.1 -125.62*temp +3.6276*temp*temp - 0.043219*temp*temp*temp)
      CASE (3)
         ! http://www.geo.uu.nl/Research/Geochemistry/kb/Knowledgebook/O2_transfer.pdf
         schmidt = (1.0 + 3.4e-3*salt)
         schmidt = schmidt * (1800.6 -120.1*temp +3.7818*temp*temp - 0.047608*temp*temp*temp)
      CASE (4)
         ! CH4 one from Arianto Santoso <abs11@students.waikato.ac.nz>
         schmidt = 2039.2 - (120.31*temp) + (3.4209*temp*temp) - (0.040437*temp*temp*temp)
         schmidt = schmidt / 600
      CASE (5)
         ! CH4 from Sturm et al. 2014 (ex Wanninkhof, 1992)
         schmidt = 1897.8 - (114.28*temp) + (3.2902*temp*temp) - (0.039061*temp*temp*temp)
      CASE (6)
         ! N2O from Sturm et al. 2014 (ex Wanninkhof, 1992)
         schmidt = 2055.6 - (137.11*temp) + (4.3173*temp*temp) - (0.054350*temp*temp*temp)
      END SELECT
      !print *,'schmidt aed:',schmidt
      !print *,'schmidt aed 1:',(0.9 + 0.1*salt/35.0)*(1953.4+temp*(-128.0+temp*(3.9918-temp*0.050091)))

      ! Gas transfer velocity (cm/hr)
      SELECT CASE (piston_model_l)
      CASE (1)
        ! k = a u^2 (Sc/660)^-x : Wanninkhof 1992
        a = 0.31
        x = 0.50
        IF( windsp <3.) x = 0.66
        k_wind = a * (windsp**2) * (schmidt/660.0)**(-x)
      CASE (2)
        ! k = a u^2 (Sc/660)^-x : Wanninkhof 2014
        a = 0.251
        x = 0.50
        k_wind = a * (windsp**2) * (schmidt/660.0)**(-x)
      CASE (3)
        ! k = a u^2 (Sc/600)^-x : Ho et al., 2011
        a = 0.26
        x = 0.50
        k_wind = a * (windsp**2) * (schmidt/600.0)**(-x)
      CASE (4)
        ! k = K (Sc/600)^-x : Ho et al., 2016
        a = 0.266
        x = 0.50
        k_wind = ((0.77*vel_l**x)*(depth**(-x)) + a*(windsp)**2) * (schmidt/600.0)**(-x)
      CASE (5)
        ! k = K (Sc/600)^-x : Raymond and Cole, 2001
        a = 1.91
        x = 0.50
        k_wind = 1.91*exp(0.35*windsp) * (schmidt/600.0)**(-x)
      CASE (6)
        ! k = K (Sc/600)^-x : Borge et al., 2004
        a = 2.58
        x = 0.50
        k_wind = (1.0 + (1.719*vel_l**x)*(depth**x) + a*windsp) * (schmidt/600.0)**(-x)
      CASE (7)
        ! k = K (Sc/600)^-x : Rosentreter et al., 2016 CO2
        x = 0.50
        k_wind = (-0.08 + 0.26*vel_l + 0.83*windsp +0.59*depth ) * (schmidt/600.0)**(-x)
      CASE (8)
        ! k = K (Sc/600)^-x : Rosentreter et al., 2016 CH4
        x = 0.50
        k_wind = (-1.07 + 0.36*vel_l + 0.99*windsp +0.87*depth ) * (schmidt/600.0)**(-x)
      CASE (9)
        ! k = K (Sc/600)^-x : Liss and Merlivat, 1986
        x = 0.50
        IF (windsp <3) THEN
          a = 0.17*windsp
        ELSE IF (windsp <13) THEN
          a = 2.85*windsp - 9.65
        ELSE
          a = 5.9*windsp - 49.3
        ENDIF
        k_wind = a * (schmidt/600.0)**(-x)
      END SELECT

   !ENDIF

   ! convert to m/s
   k_wind = k_wind / 3.6e5

   !-----------------------------------------------
   ! Compute k_flow
   k_flow = 0.0_dbl_kind   ! The above options are including flow in estuary ones.

   !-----------------------------------------------
   ! piston velocity is the sum due to flow and wind
   aed_gas_piston_velocity = k_flow + k_wind
   !pv = k_flow + k_wind

END FUNCTION aed_gas_piston_velocity
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++







end module kei_CO2
