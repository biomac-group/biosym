"""
Smooth metabolic energy rate of Hill-type muscles.

``bhargava_act_rate`` is the continuous, activation-driven variant of the Bhargava et al. (J Biomech, 2004) model of the
BioMAC-Sim-Toolbox (``getEratec_bhargavaact``, Koelewijn and Gambietz) with two corrections of ours. The MATLAB analytic
Jacobian is replaced by JAX autodiff. ``umberger_rate`` is a line-by-line port of the toolbox's non-smooth Umberger et al.
(2010) model (``getErate_Umberger``), unchanged.

The Bhargava rate of one muscle is ``A + M + S + w`` (W): activation heat, maintenance heat, shortening-lengthening heat and
mechanical work. With ``mmass = F_max / sigma * l_ceopt * rho``, the fast-twitch fraction ``FT`` (``ST = 1 - FT``), the
activation ``a``, ``delta = max(a - 1, 0)`` and the fibre length ``l_ce``::

    u_f = 1 - cos(pi/2 min(a, 1)) + pi/2 delta + delta^2          fast-twitch activation term
    u_s = 4/pi a + delta^2                                         slow-twitch activation term (ours)
    A   = phi mmass (FT A_F u_f + ST A_S u_s)                      phi = 0.2
    M   = lM(l_ce) mmass (FT M_F u_f + ST M_S u_s)
    S   = -(0.16 a F_iso F_max + 0.18 F_ce) v_s - 0.157 max(0, F_ce v_ce l_ceopt)   shortening velocity v_s <= 0 (nominal form)
    w   = max(0, -F_ce v_ce l_ceopt)                               positive work only; no credit for negative work

Changes with respect to the nominal Bhargava model
--------------------------------------------------
The nominal model is Bhargava et al. (2004) as the toolbox implements it without smoothing (``getErate_bhargava``): the
activation and maintenance heat from the stimulation ``u`` (``u_f = 1 - cos(pi/2 u)``, ``u_s = sin(pi/2 u)``, ``u <= 1``),
``phi = 0.06 + exp(-t_stim u / 0.045 s)``, ``lM`` piecewise linear (0.5 below ``l_ce = 0.5``, ``l_ce`` to 1, ``3 - 2 l_ce``
to 1.5, 0 beyond), ``S = -alpha v_ce l_ceopt`` with ``alpha = 0.16 a F_iso F_max + 0.18 F_ce`` for ``v_ce <= 0``
(shortening) and ``alpha = 0.157 F_ce`` for ``v_ce > 0`` (lengthening), and the signed work ``w = -F_ce v_ce l_ceopt`` (negative
work is subtracted).

1. Nominal model to the toolbox's smooth variants (``getEratec_bhargava`` and ``bhargavaact``; kept as they are in the
   ``bhargavaact`` of the toolbox):

   * the activation and maintenance heat use the activation ``a`` instead of the stimulation, and beyond ``a = 1`` their
     terms continue with a linear plus quadratic extension (the activation may exceed 1 in the optimisation, up to the
     bound of 5), where the nominal terms are only defined up to 1;
   * ``phi = 0.2`` is constant instead of the decaying ``0.06 + exp(-t_stim u / 0.045 s)``;
   * the work is the positive part only, ``w = max(0, -F_ce v_ce l_ceopt)``, so negative work is not credited (the nominal
     MATLAB has ``max(0, .)`` commented out and subtracts it);
   * ``epsilon`` smooths ``max``/``min`` (``sqrt(x**2 + epsilon**2)``): the shortening/lengthening split of the velocity, the
     work, and ``lM``, which stays the same piecewise-linear function.

2. Toolbox smooth variants to biosym (ours):

   * **Shortening-lengthening heat.** The nominal model puts the larger coefficient ``0.16 a F_iso F_max + 0.18 F_ce`` on the
     shortening velocity and ``0.157 F_ce`` on the lengthening velocity. The smooth toolbox variants (``getEratec_bhargava``
     and ``bhargavaact``) multiply them with the opposite velocities (``S = -alpha_l v_l - alpha_s v_s``, with ``alpha_l`` the
     large one and commented "for shortening", and the nominal expression left as a comment), which gives a large heat
     credit while lengthening and a shortening heat about three times too small. biosym restores the nominal form
     ``S = -(0.16 a F_iso F_max + 0.18 F_ce) v_s - 0.157 F_ce v_ce l_ceopt [v_ce > 0]``: the larger coefficient on shortening
     and the nominal model's small heat credit while lengthening. The credit is written as 0.157 times the power the
     muscle absorbs, ``smoothmax(0, F_ce v_ce l_ceopt) = 0.5 (x + sqrt(x**2 + epsilon**2))``, the smoothing of the work term
     (``w - w_bar``), instead of ``0.157 F_ce v_l`` with a smoothed lengthening velocity ``v_l``: that left
     ``epsilon l_ceopt / 2`` of lengthening velocity at ``v = 0``, a credit of a few mW per muscle that can exceed the power
     absorbed. For ``|v_ce|`` much larger than ``epsilon`` the two are identical. ``lengthening_heat=False`` drops the
     lengthening term (an option, not a change of the model).
   * **Slow-twitch activation.** ``sin(pi/2 a)`` is concave in ``a``, which makes the activation heat of slow-twitch muscles
     reward switching activation on and off. biosym uses the line ``4/pi a`` (slope ``4/pi`` beyond ``a = 1`` as well) that has
     the same integral over ``a`` in [0, 1] as the sine (2/pi), so the average slow-twitch heat is kept; it is 0 at ``a = 0``
     and 4/pi instead of 1 at ``a = 1``. The activation heat is convex in ``a``.

   * **Activation terms at ``a = 1``.** The toolbox switches between the terms below and above 1 with ``max(a - 1, 0)`` and
     ``min(a, 1)``, which is continuous in the first derivative only: the second derivative jumps from 0 to 2 at ``a = 1``
     (for the fast-twitch, the slow-twitch and the ``delta**2`` terms alike). biosym uses the smooth maximum
     ``delta = 0.5 (a - 1 + sqrt((a - 1)**2 + 0.01**2))`` and ``min(a, 1) = a - delta``, so the second derivative moves
     continuously over a band of about 0.05 around ``a = 1``; away from it the terms are the toolbox's (the difference is
     below 1e-4 of the heat for ``a`` below 0.9).

   The fast-twitch activation term, the maintenance heat and the work term are those of the toolbox's ``bhargavaact``. A
   solution optimised with the toolbox's heat is not an optimum of this one. Restoring the nominal heat alone raises the rate of the
   1.2 m/s walking solutions that were optimised with the toolbox's heat by about 14 % (3.0 to 3.4 W/kg).

Conventions that are easy to get wrong (all as in MATLAB and in the muscle models):

* ``l_ce`` is the fibre length in optimal fibre lengths and ``v_ce`` its rate in optimal fibre lengths per second, positive
  when lengthening; the SI fibre velocity is ``v_ce * l_ceopt``.
* ``F_ce`` is the contractile-element force in N.
"""
import math

import jax.numpy as jnp

RHO = 1059.7        # muscle density, kg/m^3
SIGMA = 250e3       # maximum muscle stress, Pa
A_F, A_S = 133.0, 40.0    # activation heat rates, fast/slow, W/kg
M_F, M_S = 111.0, 74.0    # maintenance heat rates, fast/slow, W/kg
PHI = 0.2
ACTIVATION_SMOOTHING = 1e-2   # width of the smooth transition of the activation terms at a = 1 (activation units)
SLOW_TWITCH_SLOPE = 4.0 / math.pi   # slow-twitch activation term: a line with the same integral over [0, 1] as sin(pi/2 a)

# Fraction of fast-twitch fibres per muscle (BioMAC Gait3d.initModel), keyed by
# the muscle name without its _r/_l suffix.
FAST_TWITCH = {
    "glut_med1": 0.5, "glut_med2": 0.5, "glut_med3": 0.5,
    "glut_min1": 0.5, "glut_min2": 0.5, "glut_min3": 0.5,
    "semimem": 0.5, "semiten": 0.5, "bifemlh": 0.35, "bifemsh": 0.35,
    "sar": 0.5, "add_long": 0.35, "add_brev": 0.55,
    "add_mag1": 0.45, "add_mag2": 0.45, "add_mag3": 0.45,
    "tfl": 0.3, "pect": 0.55, "grac": 0.45,
    "glut_max1": 0.5, "glut_max2": 0.5, "glut_max3": 0.5,
    "iliacus": 0.5, "psoas": 0.5, "quad_fem": 0.5, "gem": 0.5, "peri": 0.5,
    "rect_fem": 0.55, "vas_med": 0.5, "vas_int": 0.5, "vas_lat": 0.55,
    "med_gas": 0.45, "lat_gas": 0.45, "soleus": 0.25, "tib_post": 0.45,
    "flex_dig": 0.6, "flex_hal": 0.5, "tib_ant": 0.3,
    "per_brev": 0.55, "per_long": 0.4, "per_tert": 0.65,
    "ext_dig": 0.6, "ext_hal": 0.5,
    "ercspn": 0.4335, "intobl": 0.5, "extobl": 0.5,
}


def fast_twitch_fractions(muscle_names):
    """
    Fast-twitch fibre fraction for each muscle name.

    Parameters
    ----------
    muscle_names : list of str
        Muscle names with a ``_r`` / ``_l`` suffix.

    Returns
    -------
    list of float
        One fraction per name. Raises ``KeyError`` for a muscle without an entry:
        the metabolic cost of an unknown fibre type is not defined.
    """
    out = []
    for name in muscle_names:
        stem = name[:-2] if name.endswith(("_r", "_l")) else name
        if stem not in FAST_TWITCH:
            raise KeyError(f"No fast-twitch fraction for muscle '{name}'.")
        out.append(FAST_TWITCH[stem])
    return out


def bhargava_act_rate(F_ce, act, l_ce, v_ce, fmax, l_ceopt, FT, width, epsilon, lengthening_heat=True):
    """
    Energy rate of each muscle in W.

    Parameters
    ----------
    F_ce : jax.Array
        Contractile-element force, N.
    act : jax.Array
        Activation.
    l_ce, v_ce : jax.Array
        Fibre length (optimal lengths) and its rate (optimal lengths / s). ``v_ce > 0`` is lengthening and ``v_ce < 0``
        shortening, the convention of the muscle models' ``Lce_dot`` (force-velocity curve), so ``-F_ce v_ce`` is the
        positive work of a shortening muscle.
    fmax, l_ceopt, FT, width : jax.Array
        Peak isometric force (N), optimal fibre length (m), fast-twitch fraction
        and force-length width, per muscle.
    epsilon : float
        Smoothing of the max/min operators.
    lengthening_heat : bool, optional
        ``False`` drops the lengthening term of the shortening-lengthening heat, so lengthening is free and earns no
        heat. Default True.

    Returns
    -------
    jax.Array
        ``A + M + S + w`` per muscle, W.

    Notes
    -----
    Three terms differ from the BioMAC-Sim-Toolbox's ``getEratec_bhargavaact`` (see the module docstring for the complete
    list of changes with respect to the nominal Bhargava model); the others (fast-twitch activation, maintenance, work) are
    the toolbox's.

    * Shortening-lengthening heat ``S = -(0.16 a F_iso F_max + 0.18 F_ce) v_s - 0.157 smoothmax(0, F_ce v_ce l_ceopt)`` with
      ``v_s <= 0`` the shortening velocity, as in the nominal model: the larger coefficient on shortening and a small heat
      credit while lengthening, 15.7 % of the power the muscle absorbs. The toolbox attaches the two coefficients to the
      opposite velocities (against its own comments and its commented-out original), which gives a large heat credit while
      lengthening and a shortening heat about three times too small. The credit is written through the absorbed power, not
      through a smoothed lengthening velocity (nominally ``0.157 F_ce v``), which would leave ``epsilon l_ceopt / 2`` of
      lengthening velocity at ``v = 0``.
    * Slow-twitch activation term ``4/pi * a`` (the same slope beyond ``a = 1``) instead of ``sin(pi/2 a)``, which is
      concave in ``a`` and makes the activation heat of slow-twitch muscles reward switching activation on and off. The
      line has the same integral over ``a`` in [0, 1] as the sine (2/pi), so the average slow-twitch heat is kept.
    * The activation terms switch at ``a = 1`` through a smooth maximum (width ``ACTIVATION_SMOOTHING``) instead of
      ``max``/``min``, which removes the jump of their second derivative.
    """
    mmass = (fmax / SIGMA) * l_ceopt * RHO
    ST = 1.0 - FT

    # smooth max(a - 1, 0) and, with min(a, 1) = a - max(a - 1, 0), smooth min(a, 1): no kink at a = 1
    delta = 0.5 * (act - 1.0 + jnp.sqrt((act - 1.0) ** 2 + ACTIVATION_SMOOTHING**2))
    a_c = act - delta
    u_f = 1.0 - jnp.cos(jnp.pi / 2 * a_c) + (jnp.pi / 2) * delta + delta**2
    u_s = SLOW_TWITCH_SLOPE * act + delta**2     # linear in the activation (same slope beyond a = 1), not the toolbox's concave sin(pi/2 a)

    F_iso = jnp.exp(-((l_ce - 1.0) ** 2) / width**2)

    A = PHI * mmass * (FT * A_F * u_f + ST * A_S * u_s)

    lm1 = 0.5 + 0.5 * (l_ce - 0.5 + jnp.sqrt((l_ce - 0.5) ** 2 + epsilon**2))
    lm2 = 0.5 * ((-2 * l_ce + 3) + jnp.sqrt((-2 * l_ce + 3) ** 2 + epsilon**2))
    lM = lm2 - 0.5 * (lm2 - lm1 + jnp.sqrt((lm2 - lm1) ** 2 + epsilon**2))
    M = lM * mmass * (FT * M_F * u_f + ST * M_S * u_s)

    v_ce_s = 0.5 * (v_ce - jnp.sqrt(v_ce**2 + epsilon**2)) * l_ceopt   # shortening, <= 0
    big = 0.16 * act * F_iso * fmax + 0.18 * F_ce                       # shortening coefficient

    # Mechanical work: positive part only. The negative part, the power a lengthening muscle absorbs, comes from the same
    # smoothing, w - w_bar = smoothmax(0, F_ce v_ce l_ceopt), and the lengthening heat credit is a fraction of it.
    w_bar = -F_ce * v_ce * l_ceopt
    w = 0.5 * (w_bar + jnp.sqrt(w_bar**2 + epsilon**2))
    absorbed = w - w_bar
    S = -big * v_ce_s - (0.157 * absorbed if lengthening_heat else 0.0)

    return A + M + S + w


def umberger_rate(F_ce, stim, act, l_ce, v_ce, fmax, l_ceopt, FT, width, v_max):
    """
    Energy rate of each muscle in W, the Umberger et al. (2010) model (no subtraction of negative work).

    Line-by-line port of the BioMAC-Sim-Toolbox's ``getErate_Umberger`` (Koelewijn), the non-smooth version for post-
    processing a solution; its max/min/step operators are not differentiated.

    Parameters
    ----------
    F_ce : jax.Array
        Contractile-element force, N.
    stim, act : jax.Array
        Neural excitation and activation.
    l_ce, v_ce : jax.Array
        Fibre length (optimal lengths) and its rate (optimal lengths / s); ``v_ce > 0`` is lengthening, as in the
        muscle models. The heat is positive in both directions (larger coefficients when shortening).
    fmax, l_ceopt, FT, width, v_max : jax.Array
        Peak isometric force (N), optimal fibre length (m), fast-twitch fraction, force-length width and maximum
        shortening velocity (optimal lengths / s), per muscle.

    Returns
    -------
    jax.Array
        ``(h_am + h_sl + w_ce) * muscle mass`` per muscle, W.
    """
    S = 1.5                                               # aerobic
    mus_mass = fmax / SIGMA * RHO * l_ceopt
    A = jnp.where(stim > act, stim, 0.5 * (stim + act))
    F_iso = jnp.exp(-((l_ce - 1.0) ** 2) / width ** 2)

    v_cemax_ft = v_max
    v_cemax_st = v_max / 2.5
    # activation and maintenance heat
    Nh_am = jnp.where(act <= 1.0 - FT, 25.0, 128.0 * FT + 25.0)
    A_am = jnp.maximum(A, 0.0) ** 0.6
    h_am = jnp.where(l_ce <= 1.0, Nh_am * A_am * S, (0.4 * Nh_am + 0.6 * Nh_am * F_iso) * A_am * S)

    # shortening and lengthening heat
    alpha_st = 100.0 / v_cemax_st
    alpha_ft = jnp.where(act > 1.0 - FT, 153.0 / v_cemax_ft, 0.0)
    alpha_l = 0.3 * alpha_st
    smaller = alpha_st * v_cemax_st < -alpha_st * v_ce * (1.0 - FT)
    greater = alpha_st * v_cemax_st > -alpha_st * v_ce * (1.0 - FT)
    shorten = 100.0 * smaller - alpha_st * v_ce * (1.0 - FT) * greater - alpha_ft * v_ce * FT
    Nh_sl = jnp.where(v_ce > 0, alpha_l * v_ce, shorten)
    A_sl = jnp.where(v_ce > 0, A, A ** 2)
    h_sl = Nh_sl * A_sl * S
    h_sl = jnp.where(l_ce > 1.0, h_sl * F_iso, h_sl)

    w_ce = jnp.maximum(0.0, -F_ce * v_ce * l_ceopt / mus_mass)
    return (h_am + h_sl + w_ce) * mus_mass
