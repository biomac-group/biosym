"""
Smooth metabolic energy rate of Hill-type muscles.

``bhargava_act_rate`` is the continuous, activation-driven variant of Bhargava
et al. (J Biomech, 2004) from the BioMAC-Sim-Toolbox (``getEratec_bhargavaact``,
Koelewijn and Gambietz). It is a line-by-line port; the MATLAB analytic Jacobian
is replaced by JAX autodiff.

Differences between the models that are easy to get wrong (all as in MATLAB):

* ``l_ce`` is the fibre length in optimal fibre lengths and ``v_ce`` its rate in
  optimal fibre lengths per second; the SI fibre velocity is ``v_ce * l_ceopt``.
* ``F_ce`` is the contractile-element force in N.
* the heat terms use the activation (not the stimulation) and a constant
  ``phi = 0.2``.
* beyond ``act = 1`` the activation terms continue with a linear plus quadratic
  extension instead of a kink.
* ``epsilon`` smooths the max/min operators (``sqrt(x**2 + epsilon**2)``).
"""

import jax.numpy as jnp

RHO = 1059.7        # muscle density, kg/m^3
SIGMA = 250e3       # maximum muscle stress, Pa
A_F, A_S = 133.0, 40.0    # activation heat rates, fast/slow, W/kg
M_F, M_S = 111.0, 74.0    # maintenance heat rates, fast/slow, W/kg
PHI = 0.2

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


def bhargava_act_rate(F_ce, act, l_ce, v_ce, fmax, l_ceopt, FT, width, epsilon):
    """
    Energy rate of each muscle in W.

    Parameters
    ----------
    F_ce : jax.Array
        Contractile-element force, N.
    act : jax.Array
        Activation.
    l_ce, v_ce : jax.Array
        Fibre length (optimal lengths) and its rate (optimal lengths / s).
    fmax, l_ceopt, FT, width : jax.Array
        Peak isometric force (N), optimal fibre length (m), fast-twitch fraction
        and force-length width, per muscle.
    epsilon : float
        Smoothing of the max/min operators.

    Returns
    -------
    jax.Array
        ``A + M + S + w`` per muscle, W.
    """
    mmass = (fmax / SIGMA) * l_ceopt * RHO
    ST = 1.0 - FT

    delta = jnp.maximum(act - 1.0, 0.0)
    a_c = jnp.minimum(act, 1.0)
    u_f = 1.0 - jnp.cos(jnp.pi / 2 * a_c) + (jnp.pi / 2) * delta + delta**2
    u_s = jnp.sin(jnp.pi / 2 * a_c) + delta**2

    F_iso = jnp.exp(-((l_ce - 1.0) ** 2) / width**2)

    A = PHI * mmass * (FT * A_F * u_f + ST * A_S * u_s)

    lm1 = 0.5 + 0.5 * (l_ce - 0.5 + jnp.sqrt((l_ce - 0.5) ** 2 + epsilon**2))
    lm2 = 0.5 * ((-2 * l_ce + 3) + jnp.sqrt((-2 * l_ce + 3) ** 2 + epsilon**2))
    lM = lm2 - 0.5 * (lm2 - lm1 + jnp.sqrt((lm2 - lm1) ** 2 + epsilon**2))
    M = lM * mmass * (FT * M_F * u_f + ST * M_S * u_s)

    v_ce_s = 0.5 * (v_ce - jnp.sqrt(v_ce**2 + epsilon**2)) * l_ceopt   # shortening
    v_ce_l = 0.5 * (v_ce + jnp.sqrt(v_ce**2 + epsilon**2)) * l_ceopt   # lengthening
    alpha_l = 0.16 * act * F_iso * fmax + 0.18 * F_ce
    alpha_s = 0.157 * F_ce
    S = -alpha_l * v_ce_l - alpha_s * v_ce_s

    w_bar = -F_ce * v_ce * l_ceopt
    w = 0.5 * (w_bar + jnp.sqrt(w_bar**2 + epsilon**2))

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
        Fibre length (optimal lengths) and its rate (optimal lengths / s).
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
