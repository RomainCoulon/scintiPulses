# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 16:52:24 2024

@author: romain.coulon
"""

import numpy as np
import scipy.ndimage as sp
from scipy.signal import butter, filtfilt, lfilter
from scipy.stats import truncnorm

# np.trapz was renamed np.trapezoid in NumPy 2.0 and removed in later releases
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

def low_pass_filter(v, timeStep, bandwidth):
    # Calculate the Nyquist frequency
    nyquist = 0.5 / timeStep
    
    # Normalize the bandwidth with respect to the Nyquist frequency
    normal_cutoff = bandwidth / nyquist
    
    # Create a Butterworth low-pass filter
    b, a = butter(N=4, Wn=normal_cutoff, btype='low', analog=False)
    
    # Apply the filter to the voltage signal
    v_filtered = filtfilt(b, a, v)
    
    return v_filtered

def add_quantization_noise(v, coding_resolution_bits, full_scale_range):
    # Calculate the number of quantization levels
    num_levels = 2**coding_resolution_bits
    
    # Determine the quantization step size
    quantization_step_size = full_scale_range / num_levels
    
    # Generate noise uniformly distributed between -0.5 and 0.5 of the quantization step size
    # noise = np.random.uniform(-0.5, 0.5, size=len(v)) * quantization_step_size
    
    # Add the noise to the original signal
    v_noisy = np.round(v/quantization_step_size)*quantization_step_size
    
    return v_noisy

def saturate(v, full_scale_range):
    v_clipped = np.clip(v, -full_scale_range / 2, full_scale_range / 2)
    return v_clipped

def rc_filter(v, tau, dt):
    """
    Apply an RC filter to the voltage signal v.

    Parameters:
    v (numpy array): Input voltage signal.
    tau (float): Time constant of the RC filter.
    dt (float): Sampling interval.

    Returns:
    numpy array: Filtered voltage signal.
    """
    alpha = dt / (tau + dt)
    v_out = np.zeros_like(v)
    v_out[0] = v[0]  # Initial condition

    for i in range(1, len(v)):
        v_out[i] = alpha * v[i] + (1 - alpha) * v_out[i-1]

    return v_out

def csp_filter(v, tau, dt):
    """
    Charge-sensitive preamplifier (integrator with a resistive feedback discharge).

    The anode signal v is a charge-per-sample waveform scaled by 1/C, so that the sum of v over a
    pulse equals Q/C. The preamplifier accumulates this charge on its feedback capacitor, which
    discharges through the feedback resistor with the time constant tau = Rf*Cf:

        v_out[i] = v_out[i-1]*exp(-dt/tau) + v[i]

    A charge Q therefore produces a step of height Q/C that decays exponentially with tau.

    Parameters:
    v (numpy array): Input anode signal (V per sample).
    tau (float): Decay time constant of the feedback network (s).
    dt (float): Sampling interval (s).

    Returns:
    numpy array: Preamplifier output voltage (V), before the charge gain.
    """
    return lfilter([1.0], [1.0, -np.exp(-dt / tau)], v)

def stopping_power_electron(e, rho=0.98, Z=3.251556, A=5.944938):
    """
    Mass collision + radiative stopping power of an electron in an organic
    liquid-scintillator-like medium.

    Uses the relativistic Bethe formula above 20 keV and the Joy-Luo (1989)
    modification below, following the same physics as TDCRPy's stopping
    power model (https://doi.org/10.18434/T4NC7P), reimplemented here so
    that scintiPulses has no runtime dependency on TDCRPy.

    Parameters
    ----------
    e : float
        Kinetic energy of the electron in eV.
    rho : float, optional
        Density of the scintillator in g/cm3. The default is 0.98.
    Z : float, optional
        Mean atomic number of the scintillator. The default is 3.251556.
    A : float, optional
        Mean mass number of the scintillator. The default is 5.944938.

    Returns
    -------
    float
        Stopping power dE/dx in MeV/cm.
    """
    mc_2 = 0.5109989  # MeV
    I = 64.7e-6       # MeV
    NA = 6.022e23
    ahc = 1.437e-13   # MeV.cm
    emax = 20000      # eV, validity limit of the Joy-Luo branch

    if e >= emax:
        e1 = e * 1e-6  # MeV
        gamma = (e1 + mc_2) / mc_2
        beta_2 = 1 - 1 / gamma**2
        tau = e1 / mc_2
        terma = np.log(tau**2 * (tau + 2) / 2)
        termb = 1 + tau * tau / 8 - (2 * tau + 1) * np.log(2)
        termc = (tau + 1)**2
        B0 = terma + termb / termc
        sc = 0.1535 / beta_2 * Z / A * (B0 - 2 * np.log(I / mc_2))
        term3 = NA * (Z**2) * rho * (e1 + mc_2) / (137 * (mc_2**2) * A)
        term4 = 4 * np.log(2 * gamma) - 4 / 3
        sr = (ahc**2) * term3 * term4
        dEdx = (sc + sr) * rho  # MeV/cm
    else:
        k = 0.85
        gamma = (e * 1e-6 + mc_2) / mc_2
        beta_2 = 1 - 1 / gamma**2
        if beta_2 <= 0:
            dEdx = 0.0
        else:
            stop_num = np.log(1.166 * (e * 1e-6 + k * I) / I)
            dEdx = (0.1535 / beta_2) * (Z / A) * stop_num * rho * 1.982  # MeV/cm

    return dEdx

def birks_quenched_energy(E, kB, nE=100):
    """
    Quenched energy of an electron fully stopped in the scintillator,
    according to Birks' law of ionisation quenching.

    ref: J.B. Birks, "The Theory and Practice of Scintillation Counting", 1964.

    Parameters
    ----------
    E : float
        Deposited (initial) energy of the electron in keV.
    kB : float
        Birks constant in cm/MeV.
    nE : integer, optional
        Number of points used to discretize the Birks integral. The default is 100.

    Returns
    -------
    float
        Quenched energy in keV.
    """
    if E <= 0:
        return 0.0
    e_dis = np.linspace(0, E * 1e3, nE)  # eV
    f = 1.0 / (1 + kB * np.array([stopping_power_electron(e) for e in e_dis]))
    q = _trapezoid(f, e_dis)  # eV
    return q * 1e-3  # keV

def tta_delayed_yield(E, Sd, kd, nE=100):
    """
    Mean number of delayed (TTA) photons produced by an electron of initial
    energy E fully stopped in the scintillator, through a Birks-like
    saturating model of the local triplet interaction density.

    Note this is a distinct mechanism from Birks' ionisation quenching
    (see birks_quenched_energy): Birks' kB quenches the Sn->S1 internal
    conversion feeding the *prompt* singlet population, whereas Sd/kd here
    govern how much of the deposited energy ends up producing triplets
    that later undergo triplet-triplet annihilation (T1+T1->S1) and
    contribute to the *delayed* component. The saturation with kd reflects
    that, at high dE/dx, the local triplet population itself saturates.

    mu_delayed(E) = integral_0^E [Sd*dE/dx] / [1 + kd*dE/dx] dE

    Parameters
    ----------
    E : float
        Deposited (initial) energy of the electron in keV.
    Sd : float
        TTA efficiency factor (delayed photons per keV in the low dE/dx limit).
    kd : float
        Saturation constant of the triplet interaction density, in cm/MeV.
    nE : integer, optional
        Number of points used to discretize the integral. The default is 100.

    Returns
    -------
    float
        Mean number of delayed (TTA) photons.
    """
    if E <= 0 or Sd <= 0:
        return 0.0
    e_dis = np.linspace(0, E * 1e3, nE)  # eV
    S = np.array([stopping_power_electron(e) for e in e_dis])  # MeV/cm
    f = Sd * S / (1 + kd * S)
    mu = _trapezoid(f, e_dis) * 1e-3  # same eV->keV-equivalent scaling as birks_quenched_energy
    return mu

def cr_filter(v, tau, dt):
    """
    Apply a CR filter to the voltage signal v.

    Parameters:
    v (numpy array): Input voltage signal.
    tau (float): Time constant of the CR filter.
    dt (float): Sampling interval.

    Returns:
    numpy array: Filtered voltage signal.
    """
    alpha = tau / (tau + dt)
    v_out = np.zeros_like(v)
    v_out[0] = v[0]  # Initial condition

    for i in range(1, len(v)):
        v_out[i] = alpha * (v_out[i-1] + v[i] - v[i-1])
        # v_out[i] = (v[i] - v[i-1])

    return v_out

def scintiPulses(Y, arrival_times=False, tN=1e-4, fS=1e9, nChannel=1,
                                 tau1 = 4.6e-9, tau2 = 120e-9, p2 = 0.1,
                                 quenching = False, kB = 0.008, nE = 100,
                                 TTA_yield = False, TTA_kinetics = False, Sd = 0.005, kd = 0.01,
                                 F=1, lambda_ = 1e4, L = 5.11, C = 5e-12, G0=20e6, sigma_G = 0, I=-1,
                                 tauS = 2.23e-9, rendQ = 0.25,
                                 afterPulses = False, pA = 1e-3, tauA = 5e-6, sigmaA = 1e-6,
                                 darkNoise=False, fD = 1e-4,
                                 electronicNoise=False, sigmaRMS = 0.01,
                                 pream = False, G1 = 1, tauRC = 0.5e-6,
                                 ampli = False, G2 = 1, tauCR = 2e-6, nCR=1,                                 
                                 digitization=False, fc = 0.4e9, R=10, Vs=0.5):
    """
    This function simulate a signal from a scintillation detector.

    The default values reproduce a TDCR liquid scintillation counter calibrated experimentally:
    Hamamatsu R331-05 PMTs (G0 = 20e6, C = 5 pF, tauS = 2.23 ns, rendQ = 0.25), a CAEN DT5751
    digitizer (fS = 1 GS/s, 10 bits, +/-0.5 V) and a 55Fe source in Ultima Gold described by a
    double-exponential light pulse (tau1 = 4.6 ns, tau2 = 120 ns, p2 = 0.10, L = 5.11 keV-1).

    Parameters
    ----------
    Y : list
        vector of deposited energies in keV.
    arrival_times : boolean or list
        list of events times in s. The default is False
    tN : float, optional
        duration of the signal frame in s. The default is 1e-4.
    fS : float, optional
        sampling rate in Sample/s. The default is 1 GS/s.
    tau1 : float, optional
        decay period of the prompt fluorescence in s. The default is 4.6 ns (Ultima Gold; about 3.6 ns for toluene).
    tau2 : float, optional
        characteristic time of the delayed fluorescence through TTA (T1+T1->S1) transition in s. If TTA_kinetics=True, the
        delayed component does not decay exponentially: it follows the Voltz bimolecular kinetics 1/(1+t/tau2)^2, the exact
        shape of a triplet population undergoing pure second-order (diffusion-free) annihilation. If TTA_kinetics=False,
        tau2 instead sets the decay time of a plain exponential delayed component (the original "double exponential"
        model). The default is 120 ns (exponential kinetics).
    p2 : float, optional
        only used when TTA_yield=False: fixed fraction of the total (prompt) light yield converted into delayed
        fluorescence, mean_n_s_delayed = p2*Nph (the double-exponential, fixed-fraction model). The default is 0.1.
    quenching : boolean, optional
        reduce the prompt fluorescence yield to the Birks-quenched energy Eq(Y,kB), i.e. ionisation quenching of the
        Sn->S1 internal-conversion pathway feeding the prompt singlet population. This is a distinct mechanism from the
        delayed (TTA) channel below and does not feed it. The default is False.
    kB : float, optional
        Birks constant in cm/MeV, used only when quenching=True. The default is 0.008 cm/MeV.
    nE : integer, optional
        number of points used to discretize the Birks quenching integral Eq(Y,kB) and the TTA integral mu_delayed(Y,Sd,kd)
        below. The default is 100.
    TTA_yield : boolean, optional
        selects the model used for the mean number of delayed photons per event. If True, the delayed yield follows the
        Birks-like saturating TTA model mu_delayed(Y) = integral_0^Y [Sd*dE/dx]/[1+kd*dE/dx] dE (mean number of delayed
        photons growing with the local stopping power dE/dx, see Sd and kd). If False, falls back to the original simple
        model: a fixed fraction p2 of the prompt yield. This is independent of TTA_kinetics, which selects the *time
        shape* of the delayed emission, so any combination of the two is valid (e.g. the fixed-fraction yield paired
        with Voltz kinetics). The default is False.
    TTA_kinetics : boolean, optional
        selects the time shape of the delayed emission. If True, the delayed component follows the Voltz bimolecular
        kinetics 1/(1+t/tau2)^2 (see tau2). If False, the delayed component decays as a plain exponential with decay
        time tau2. Independent of TTA_yield (see above). The default is False.
    Sd : float, optional
        only used when TTA_yield=True: TTA efficiency factor (delayed photons per keV in the low dE/dx limit). The default is 0.005.
    kd : float, optional
        only used when TTA_yield=True: saturation constant of the triplet interaction density, in cm/MeV. The default is 0.01 cm/MeV.
    F : float, optional
        Fano factor. The default is 1.
    lambda_ : float, optional
        input count rate in s-1. The default is 1e4 s-1.
    L : float, optional
        scintillation light yield in keV-1 (mean number of prompt excited states per keV). The default is 5.11 keV-1.
    C : float, optional
        capacitance of the phototube in F. The default is 5 pF.
    G0 : float, optional
        gain of the PMT. A single photoelectron gives a Gaussian pulse of peak amplitude G0*e/C (0.64 V with the
        defaults). The default is 20e6.
    sigma_G : float, optional
        relative standard deviation of the PMT gain (fraction of G0). The default is 0.
    I : integer
        voltage invertor to display positive pulses. The default is -1.
    tauS : float, optional
        standard deviation of the Gaussian single-electron pulse in s. The default is 2.23 ns.
    rendQ : float, optional
        quantum efficiency of the photon-to-charge conversion. The default is 0.25.
    nChannel : integer, optional
        number of shared photodetectors read the scintillation signal. The default is 1.
    afterPulses : boolean, optional
        add after-pulses. The default is False.
    pA : float, optional
        The probability that a primary charge contributes to an interaction with a molecule of residual gas during its multiplication process. The default is 1e-3.
    tauA : float, optional
        mean delay of after-pulses in second. The default is 5e-6 s.
    sigmaA: float, optional
        time-spread of after-pulses in second. The default is 1e-6 s.
    
    electronicNoise : boolean, optional
        add a gaussian white noise (Johnson-Nyquist noise). The default is False.
    sigmaRMS : float, optional
        root mean square value of the Johnson-Nyquist noise in volt, added to the anode signal v4. With pream=True this
        noise is integrated by the charge-sensitive preamplifier together with the signal. The default is 0.01 V.
    
    darkNoise : boolean, optional
        activate the thermoionic noise (dark noise) from PMT. The default is False.
    fD : float, optional
        frequancy of the thermoionic noise in s-1. The default is 1e4.
        
    pream : boolean, optional
        activate the charge-sensitive preamplifier: the anode charge is integrated on the feedback capacitor and
        discharged with the time constant tauRC, so each photoelectron gives a step of G1*G0*e/C. The default is False.
    G1 : float, optional
        charge gain of the preamplifier, C/Cf (anode capacitance over feedback capacitance). The default is 1.
    tauRC : float, optional
        decay time constant Rf*Cf of the preamplifier feedback in s. The default is 0.5e-6 s.
    
    ampli : boolean, optional
        activate the signal filtering through the CR filter of a fast amplifier. The default is False.
    G2 : float, optional
        gain of the fast amplifier. The default is 1.
    tauCR : float, optional
        time period of the fast amplifier in s. The default is 2e-6 s.
    nCR : float, optional
        order of the CR filter of the fast amplifier. The default is 1.
    
    digitization : boolean, optional
        simulate the digitizer. The default is False.
    fc : float, optional
        cutoff frequency of the anti-aliasing filter in s-1. 0.4*fS is recommanded. The default is 4e8 Hz.
    R : integer
        resoltion of the ADC in bit. The default is 10 bits.
    Vs:
        voltage dynamic range (+/-) in volt. The defaut is 0.5 V.

    Returns
    -------
    t : list
        time vector in s.
    v0 : list
        simulated charge density from the theoretical illumination function (in e).
    v1 : list
        simulated charge density with the shot noise from the quantum illumination function (in e).
    v2 : list
        simulated charge density with the after-pulses (in e).
    v3 : list
        simulated charge density with the dark noise (in e).
    v4 : list
        simulated volatge signal of the photodetector anode (in V).
    v5 : list
        simulated volatge signal of the photodetector anode with the Johnson-Nyquist noise (in V).
    v6 : list
        simulated volatge signal of the charge-sensitive preamplifier (in V).
    v7 : list
        simulated volatge signal of the fast amplifier (in V).
    v8 : list
        simulated volatge signal encoded by the digitizer (in V).
    y0 : list
        Dirac brush of energy (in keV).
    y1 : list
        Dirac brush of mean charges (in e).

    """
    ######################################
    ## INTERACTION EVENTS ARRIVAL TIMES ##
    ######################################
    if arrival_times:
        arrival_times = [t for t in arrival_times if t <= tN]
    else:
        arrival_times = [0]
        while arrival_times[-1]<tN:
            arrival_times.append(arrival_times[-1] + np.random.exponential(scale=1/lambda_))
        arrival_times=arrival_times[1:-1]
    
    #####################################################
    ## BOOSTRAPPING TO ATTRIBUTE ENERGY TO EACH EVENTS ##
    #####################################################
    N = len(arrival_times)
    if N>len(Y):
        # print(f"boostrap {100*len(Y)/N} %")
        Y = np.random.choice(Y, N, replace=True) # boostraping
    
    ##############################################
    ## INITIALISATION OF THE SIGNAL TIME FRAMES ##
    ##############################################
    timeStep = 1/fS
    t = np.arange(0,tN,timeStep)
    n = len(t)
    Y = np.asarray(Y)
    if quenching:
        Yq = np.array([birks_quenched_energy(Yi, kB, nE) for Yi in Y])  # Birks-quenched (light-producing) energy: Sn->S1 internal-conversion quenching, prompt channel only
    else:
        Yq = Y
    Nph = Yq*L                      # mean nb of prompt photons / decay
    if TTA_yield:
        Nph_delayed = np.array([tta_delayed_yield(Yi, Sd, kd, nE) for Yi in Y])  # mean nb of delayed (TTA) photons / decay, dE/dx dependent
    else:
        Nph_delayed = p2*Nph            # original simple model: fixed fraction of the prompt yield
    v0=np.zeros(n); y0 =np.zeros(n); y1 = np.zeros(n); v1=np.zeros((nChannel, n))
    
    ###########################################################
    ## SIMULATION OF THE DETERMINISTIC ILLUMINATION FUNCTION ##
    ###########################################################
    for i, ti in enumerate(arrival_times):
        if TTA_kinetics:
            delayed_shape = (Nph_delayed[i]/tau2) / (1+t/tau2)**2
        else:
            delayed_shape = (Nph_delayed[i]/tau2) * np.exp(-t/tau2)
        IllumFCT0 = (Nph[i]/tau1) * np.exp(-t/tau1) + delayed_shape
        IllumFCT0 *= timeStep
        IllumFCT0 *= (Nph[i]+Nph_delayed[i])/sum(IllumFCT0)
        flag0 = int(ti/timeStep)
        y0[flag0] += Y[i]
        if Nph[i] > 0 or Nph_delayed[i] > 0:
            flag = int(ti/timeStep)
            v0 += np.concatenate((np.zeros(flag),IllumFCT0[:n-flag]))
            y1[flag] += Nph[i]
    
    #####################################################
    ## SIMULATION OF THE QUANTUM ILLUMINATION FUNCTION ##
    #####################################################
    n_tp = 1-np.exp(-1/(fS*tau1)) # prompt transition probability (memoryless, exponential kinetics)
    if not TTA_kinetics:
        n_td_exp = 1-np.exp(-1/(fS*tau2)) # delayed transition probability (memoryless, exponential kinetics)
    # if TTA_kinetics=True the delayed channel is not memoryless: its transition
    # probability n_td(t) is derived below at each step from the survival
    # function of the 1/(1+t/tau2)^2 bimolecular kinetics

    for k, ti in enumerate(arrival_times):

        flag = int(ti/timeStep)       # indice of the decay event

        mean_n_s_prompt = Nph[k] # mean number of exited states leading to prompt photons
        mean_n_s_delayed = Nph_delayed[k] # mean number of exited states leading to delayed photons

        if F==1:
            n_s_prompt = np.random.poisson(mean_n_s_prompt)   # number of exited states leading to prompt photons
            n_s_delayed = np.random.poisson(mean_n_s_delayed) # number of exited states leading to delayed photons
        else:
            # rounded to a non-negative integer: n_s_prompt/n_s_delayed are decremented below by
            # integer binomial draws, and a left-over fractional residue (e.g. 0.9) can never reach
            # exactly 0, which would make the depletion while-loop below run forever
            n_s_prompt = max(0, round(truncnorm.rvs((0 - mean_n_s_prompt) / (F*mean_n_s_prompt), np.inf, loc=mean_n_s_prompt, scale=F*mean_n_s_prompt)))   # number of exited states leading to prompt photons
            n_s_delayed = max(0, round(truncnorm.rvs((0 - mean_n_s_delayed) / (F*mean_n_s_delayed), np.inf, loc=mean_n_s_delayed, scale=F*mean_n_s_delayed))) # number of exited states leading to delayed photons
        
        i = 0; n_e_prompt=[]
        while n_s_prompt>0 or ti+i*timeStep<t[-1]:            
            n_p_prompt = np.random.binomial(n_s_prompt,n_tp)         # number of prompt transitions during the interval
            # if nChannel>1:
            n_p_prompt_z = np.random.multinomial(n_p_prompt, np.ones(nChannel)/nChannel)  # shared number of prompt transitions during the interval
            n_e_prompt.append(np.random.binomial(n_p_prompt_z, rendQ))  # number of measured charges during the interval
            n_s_prompt -= n_p_prompt                                 # update of the number of exited states leading to prompt photons
            i += 1                                                   # move to next interval
        
        l = 0; n_e_delayed=[]
        while n_s_delayed>0 or ti+l*timeStep<t[-1]:
            if TTA_kinetics:
                t_l = l*timeStep
                n_td = 1 - (tau2+t_l)/(tau2+t_l+timeStep)              # time-varying hazard of the 1/(1+t/tau2)^2 TTA kinetics
            else:
                n_td = n_td_exp                                        # constant hazard (exponential kinetics)
            n_p_delayed = np.random.binomial(n_s_delayed, n_td)         # number of delayed transitions during the interval
            n_p_delayed_z = np.random.multinomial(n_p_delayed, np.ones(nChannel)/nChannel)  # shared number of delayed transitions during the interval
            n_e_delayed.append(np.random.binomial(n_p_delayed_z, rendQ))  # number of measured charges during the interval
            n_s_delayed -= n_p_delayed                                 # update of the number of exited states leading to delayed photons
            l += 1                                                     # move to next interval
            
            
        # if sum(IllumFCT0) > 0: # if at least one charge
        
        for z in range(nChannel):     # for each channel
            n_e_prompt = np.asarray(n_e_prompt)     # convert the frames in arrays
            n_e_delayed = np.asarray(n_e_delayed)
            
            if len(n_e_prompt)>0:
                if n < flag+len(n_e_prompt[:,z]):
                    # cut = flag+len(n_e_prompt[:,z])-n
                    cut = n - flag
                    # v1[z,flag:flag+len(n_e_prompt[0:n-cut,z])] += n_e_prompt[0:-cut,z]
                    v1[z,flag:n] += n_e_prompt[0:cut,z]
                else:
                    v1[z,flag:flag+len(n_e_prompt[:,z])] += n_e_prompt[:,z]
            # else:
            #     print("p",n_e_prompt)
            
            if len(n_e_delayed)>0:
                if n < flag+len(n_e_delayed[:,z]):
                    # cut = flag+len(n_e_delayed[:,z])-n
                    cut = n - flag
                    # v1[z,flag:flag+len(n_e_delayed[0:n-cut,z])] += n_e_delayed[0:-cut,z]
                    v1[z,flag:n] += n_e_delayed[0:cut,z]
                else:
                    v1[z,flag:flag+len(n_e_delayed[:,z])] += n_e_delayed[:,z]
            # else:
            #     print("d", n_e_delayed)
            
            
    ####################################
    ## SIMUALTION OF THE AFTER-PULSES ##
    ####################################
    v2=v1.copy()
    if afterPulses:
        for j in range(nChannel):
            for i, l in enumerate(v1[j]):
                if l>0:
                    a, b = (0 -tauA) / sigmaA, ((n-i)*timeStep - tauA) / sigmaA
                    delta_A = truncnorm.rvs(a, b, loc=tauA, scale=sigmaA)
                    t_iAP = int(delta_A/timeStep)
                    if i+t_iAP<n :
                        v2[(j, i+t_iAP)]+=np.random.binomial(l, pA)
    
    #########################################
    ## SIMULATION OF THE THERMOIONIC NOISE ##
    #########################################
    v3=v2.copy()
    if darkNoise:
        for j in range(nChannel):
            arrival_times2 = [0]
            while arrival_times2[-1]<tN:
                arrival_times2.append(arrival_times2[-1] + np.random.exponential(scale=1/fD, size=1))
            arrival_times2=arrival_times2[1:-1]
            for i, ti in enumerate(arrival_times2):
                flag = int(ti/timeStep)
                v3[(j,flag)]+=1
    
    ########################
    ## VOLTAGE CONVERSION ##
    ########################
    # each photoelectron is multiplied by the PMT gain G0 (relative spread sigma_G) and gives a
    # Gaussian pulse of standard deviation tauS whose PEAK is G0*e/C (single-electron pulse amplitude)
    sigmaS = tauS/timeStep                                 # charge spread in samples
    rS = int(4.0*sigmaS + 0.5)                             # kernel radius used by gaussian_filter1d (truncate=4)
    kS = np.exp(-0.5*(np.arange(-rS, rS+1)/sigmaS)**2).sum() if sigmaS > 0 else 1.0  # kernel area/peak ratio (samples)
    v4 = -I*G0*(np.random.normal(1,sigma_G,1)/C)*1.602e-19*kS*sp.gaussian_filter1d(v3,sigmaS)
    
    #####################################
    ## SIMULATION OF THE THERMAL NOISE ##
    #####################################
    v5=v4.copy()
    if electronicNoise:
        for z in range(nChannel):
            v5[z]+=sigmaRMS*np.random.normal(0,1,n)
    
    ##########################################
    ## SIMULATION OF THE PREAMPLIFIER STAGE ##
    ##########################################
    v6=v5.copy()
    if pream:
        for z in range(nChannel):
            v6[z] = G1*csp_filter(v5[z]/kS, tauRC, timeStep)  # v5/kS: anode charge per sample over C
    
    ###########################################
    ## SIMULATION OF THE AMPLIFICATION STAGE ##
    ###########################################
    v7=v6.copy()
    if ampli:
        for z in range(nChannel):
            v_stage = v6[z]
            for i in range(nCR):
                v_stage = cr_filter(v_stage, tauCR, timeStep)
            v7[z] = G2*v_stage
       
    #################################
    ## SIMULATION OF THE DIGITIZER ##
    #################################
    v8=v7.copy()
    if digitization:
        for z in range(nChannel):
            v8[z] = low_pass_filter(v7[z], timeStep, fc)
            v8[z] = add_quantization_noise(v8[z], R, Vs*2)
            v8[z] = saturate(v8[z], Vs*2)
    
    if nChannel==1:
        v1=v1[0]; v2=v2[0]; v3=v3[0]; v4=v4[0]; v5=v5[0]; v6=v6[0]; v7=v7[0]; v8=v8[0]
    
    return t, v0, v1, v2, v3, v4, v5, v6, v7, v8, y0, y1



# # import tdcrpy as td
# import matplotlib.pyplot as plt
# Y = [10] #td.TDCR_model_lib.readRecQuenchedEnergies()[0]

# fS = 1e9
# sigmaRMS = 0.01
# tauS = 10e-9
# Niter=1
# v1sum = []
# arrt = [1e-8, 2e-8]
# nc = 1
# for i in range(Niter):
#     t, v0, v1, v2, v3, v4, v5, v6, v7, v8, y0, y1 = scintiPulses(Y, arrival_times=arrt, tN=0.5e-6, fS=1e9, nChannel=1,
#                                      tau1 = 4.6e-9, tau2 = 120e-9, p2 = 0.1,
#                                      F=1, lambda_ = 1e4, L = 5, C = 5e-12, G0=20e6, sigma_G = 0, I=-1,
#                                      tauS = 2.23e-9, rendQ = 0.25,
#                                      afterPulses = False, pA = 1e-3, tauA = 5e-6, sigmaA = 1e-6,
#                                      darkNoise=False, fD = 1e-4,
#                                      electronicNoise=False, sigmaRMS = 0.01,
#                                      pream = False, G1 = 1, tauRC = 1000e-6,
#                                      ampli = False, G2 = 1, tauCR = 2e-6, nCR=1,                                 
#                                      digitization=False, fc = 0.4e9, R=10, Vs=0.5)
#     v1sum.append(sum(v1))

# print(np.mean(v1sum), np.std(v1sum))


# fig, axes = plt.subplots(nrows=nc, ncols=1, figsize=(8, 2 * nc), sharex=True)
# fig.suptitle("Signal per Channel")

# # Ensure axes is iterable even if nc == 1
# if nc == 1:
#     # plt.plot(t, v0, "-", alpha=0.4, label="illum fct")
#     plt.plot(t, v1, "-", alpha=0.6, label="shot noise")
#     # plt.plot(t, v2,"-", alpha=0.4, label="after-pulses")
#     # plt.plot(t, v3,"-", alpha=0.4, label="dark noise")
#     plt.plot(t, v4,"-", alpha=0.4, label="transimp")
#     # plt.plot(t, v5,"-", alpha=0.4, label="therm. noise")
#     # plt.plot(t, v6,"-", alpha=0.4, label="preamp.")
#     # plt.plot(t, v7,"-", alpha=0.4, label="amp.")
#     # plt.plot(t, v8,"-", alpha=0.4, label="dig.")
#     plt.ylabel(r"$v$ /V")
#     plt.legend(loc="upper right")
#     plt.grid(True)
#     plt.xlabel(r"$t$ /s")  # Set x-axis label only on last plot
#     plt.savefig("figure_0.svg")
#     plt.show()
# else:
#     for i in range(nc):
#         ax = axes[i]
#         ax.plot(t, v0, "-", alpha=0.4, label="illum fct")
#         ax.plot(t, v1[i], "-", alpha=0.6, label=f"shot noise - channel {i}")
#         # ax.plot(t, v2[i], "-", alpha=0.6, label=f"after-pulses - channel {i}")
#         # ax.plot(t, v3[i], "-", alpha=0.6, label=f"dark noise - channel {i}")
#         # ax.plot(t, v4[i], "-", alpha=0.6, label=f"transimp - channel {i}")
#         # ax.plot(t, v5[i], "-", alpha=0.6, label=f"therm. noise - channel {i}")
#         # ax.plot(t, v6[i], "-", alpha=0.6, label=f"preamp. - channel {i}")
#         # ax.plot(t, v7[i], "-", alpha=0.6, label=f"amp. - channel {i}")
#         # ax.plot(t, v8[i], "-", alpha=0.6, label=f"dig. - channel {i}")
#         ax.set_ylabel(r"$v$ /V")
#         ax.legend(loc="upper right")
#         ax.grid(True)
#     axes[-1].set_xlabel(r"$t$ /s")  # Set x-axis label only on last plot
#     plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave space for suptitle
#     plt.savefig("figure_0.svg")
#     plt.show()