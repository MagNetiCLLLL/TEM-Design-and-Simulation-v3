"""User-facing help topics, independent of widgets and numerical execution."""
from dataclasses import dataclass


@dataclass(frozen=True)
class HelpTopic:
    key: str
    title: str
    summary: str
    keywords: tuple[str, ...]
    html: str

HELP_TOPICS: tuple[HelpTopic, ...] = (
    HelpTopic(
        "quick_start",
        "Quick start",
        "Build an instrument, choose an operating preset and calculate your first beam.",
        ("start", "beginner", "workflow", "preview", "calculate", "offline"),
        """
        <p>The workbench opens on <b>Physical Layout → 2D</b>. You can inspect the
        instrument while a particle preview runs or a saved result loads.
        Choose <b>Simulation → Hard-Edge Lens FEM</b> to view electron
        trajectories for the selected FEM working point in <b>Ray Diagram</b>.</p>
        <h3>Using the column editor in an approximation</h3>
        <ol>
          <li>In <b>Instrument configuration</b>, choose <b>Configure instrument…</b>,
          select the required units and click <b>Assemble</b>.</li>
          <li>Under <b>Optical operating preset</b>, choose the group to change.
          Click <b>Apply illumination only</b> for the incident beam or
          <b>Apply projection only</b> for the optics below the specimen.
          Use both buttons in sequence to change both groups.</li>
          <li>Click <b>Update rays</b> for a fast preview. Inspect <b>Ray Diagram</b>
          and select an axial Z position.</li>
          <li>Set <b>High-accuracy rays</b>, <b>Step (mm)</b> and <b>Compute</b>,
          then click <b>Run high-accuracy once</b>.</li>
          <li>For material signals, configure <b>Sample</b> and use the calculation
          button on the desired specimen, image or spectrum page.</li>
        </ol>
        <h3>Read the result</h3>
        <p>Check the result status and captured settings before comparing plots.
        A completed calculation establishes a result for those settings and numerical
        choices; it does not certify a commercial microscope. The simulator does not
        control a real instrument.</p>
        <p>For coherent intensity and phase, use the separate
        <a href="help:coherent_beam">Electron beam workflow</a>.
        See also <a href="help:calculation">calculation controls</a>.</p>
        """,
    ),
    HelpTopic(
        "instrument",
        "Instrument configuration and components",
        "Choose installed units and edit the controls of individual components.",
        ("assembly", "FEG", "thermionic", "monochromator", "aperture", "lens",
         "deflector", "stigmator", "source", "CETCOR", "B-COR"),
        """
        <p><b>Where:</b> the instrument panel, <b>Configure instrument…</b>,
        and the <b>Optical</b>, <b>Mechanical</b> and <b>Assembly</b> component lists.</p>
        <h3>Choose hardware</h3>
        <ol>
          <li>Open <b>Configure instrument…</b>. Select the electron source and
          optional monochromator, beam blanker, C3 lens, correctors and energy filter.</li>
          <li>Review the linked physical layout and any compatibility message.</li>
          <li>Click <b>Assemble</b> to apply the selection.</li>
          <li>Select a component to inspect its available operating controls,
          position and geometry. Check the displayed units before editing.</li>
        </ol>
        <p>C1/C2, the objective, sample stage and recording hardware are part of the
        base assembly. Optional image-corrector choices include CETCOR and B-COR.
        Available controls depend on the installed hardware.</p>
        <h3>Read the result</h3>
        <p>Installed, enabled and inserted describe different hardware states.
        An aperture opening can remove electrons even when the drawing looks similar.
        Mechanical dimensions and effective optical field lengths are also separate
        quantities. After an edit, check whether displayed results belong to the
        previous settings and calculate again when needed.</p>
        <p><a href="help:layout">Physical Layout</a> explains geometry views;
        <a href="help:correctors">Hardware tuning</a> explains alignment controls.</p>
        """,
    ),
    HelpTopic(
        "calculation",
        "Operating modes and calculations",
        "Apply illumination and projection presets, choose accuracy and manage calculation scope.",
        ("Microprobe", "Nanoprobe", "Normal", "Large angle", "Image", "Diffraction",
         "CPU", "GPU", "live tuning", "cutoff", "cancel", "cache", "Simulation",
         "finite element", "hard-edge lens FEM", "material fields", "thin lens", "ideal electromagnetic coils", "ampere-turns", "numerical settings",
         "crossover", "strong excitation", "weak excitation", "Gun Lens", "C1", "spot size",
         "C2", "C3", "ADL", "Mini Condenser", "Objective", "probe current"),
        """
        <p><b>Where:</b> <b>Optical operating preset</b>, the top calculation toolbar,
        <b>Simulation</b>, and <b>Live tuning → Calculation</b>.</p>
        <ol>
          <li>In <b>Probe / illumination</b>, select Microprobe or Nanoprobe.
          For Nanoprobe, choose the available <b>Nanoprobe range</b>.
          Click <b>Apply illumination only</b> to load the available illumination
          settings and C2 aperture while keeping the projector settings.</li>
          <li>In <b>Projection</b>, select Image or Diffraction.
          Click <b>Apply projection only</b> to switch projection while preserving
          the incident beam, including hand-tuned condenser settings.
          A pending choice in the other group remains pending.</li>
          <li>Use <b>Calculate setup</b> to review calculation settings.
          Use <b>Update rays</b> for a preview. For a captured particle calculation,
          click <b>Run high-accuracy once</b> on the calculation toolbar.</li>
          <li>Use the page's own Calculate button to acquire its image or spectrum.
          Simply opening a tab does not acquire a new result.</li>
        </ol>
        <p>Normal and Large angle select different optical branches; their labels alone
        do not specify the achieved convergence angle. Read the preset status and
        measured beam result. Illumination and downstream projection have separate roles.</p>
        <h3>Checks for each mode</h3>
        <ul>
          <li><b>Nanoprobe Diffraction</b> uses electrons collected by DF or HAADF detectors
          during a specimen scan to test Si [110] dumbbell resolution.</li>
          <li>For a vacuum probe check in <b>Nanoprobe Image</b>, retract the specimen explicitly.
          Compare the probe at the object plane with the projected spot. Check projector aberrations
          separately before adjusting the upstream probe corrector.</li>
          <li><b>Microprobe Diffraction</b> reports the largest positive-current ray angle
          relative to the current-weighted chief direction. Use 0.5 mrad as a reference only.
          The alpha95 value measures the cone containing 95% of the current. Inspect the
          recorded spots independently for separation and sharpness.</li>
          <li><b>Microprobe Image</b> requires evidence of high-resolution TEM image transfer.
          Neither Microprobe check requires a Si [110] probe diameter target.</li>
        </ul>
        <h3>Illumination control roles</h3>
        <p><b>Gun Lens</b> controls the current admitted to the column through
        physical gun-aperture interception. <b>C1</b> controls microscope
        <b>spot size</b> (source imaging/demagnification) and current below C1.
        This spot-size setting is not the literal spot radius at the specimen.</p>
        <p>In Nanoprobe, <b>C2 and C3 together</b> control the probe convergence
        semi-angle. <b>C3</b> selects the Normal/Large angle branch through its
        excitation and crossover topology. <b>Mini Condenser</b> selects
        Nanoprobe/Microprobe; together with the <b>Objective</b> it forms the probe.
        The Objective controls whether the probe is focused on the specimen.
        These controls are coupled, so recheck the executed beam after tuning.</p>
        <p>The bundled finite-element working point launches 50,000 diametrically
        opposite particle pairs. Both particles in each pair carry the same current.
        Use the executed trajectories and current at the selected plane to evaluate a change.</p>
        <p>Both buttons leave the specimen, scan drives and receivers in place.
        When a preset has no calibrated lens settings, the existing excitations remain in use.
        Check the measured beam after switching. With Image applied, use
        <b>Focus Image at receiver</b> where available to refocus downstream while
        holding illumination fixed. For Ideal Coil, adjust projector currents manually
        in <b>Model Inspector</b>.</p>
        <h3>Optical tuning</h3>
        <p>The standing tuning criterion is the number and order of two-dimensional
        beam waists between the installed components. Intervals follow the actual
        component locations. An unresolved interval needs more trajectory evidence.</p>
        <p>Beam size, current, angle, specimen focus, scan pivot, conjugacy and
        aberrations are measurements. Choose a target explicitly for an individual
        adjustment. A crossover in one projected ray diagram alone does not establish
        a two-dimensional beam waist.</p>
        <h3>Calculation model and numerical resolution</h3>
        <ul>
          <li><b>Hard-Edge Lens FEM</b> displays trajectories in
          <b>Ray Diagram</b> for a working point with solved electrode and magnetic
          fields. The finite-element solve includes the complete magnetic circuits; each
          lens field is then set to zero outside an axial window around its working gap,
          and no lens field crosses a shield plane such as the gun exit. Its geometry,
          electrode voltages and winding currents belong to that working point. After changing these inputs, rebuild the fields and
          retrace the particles to obtain trajectories for the new settings.</li>
          <li><b>Thin-lens approximation</b> applies the optical action at one axial
          position. Set the position in millimetres and the signed equivalent field
          of each round lens in tesla. The displayed field integral sets magnetic
          rotation and the squared-field integral sets focusing. This representation
          uses a fixed optical calibration independent of pole geometry.</li>
          <li><b>Ideal electromagnetic coils</b> calculates the field in vacuum.
          Enter the winding envelope, number of turns and signed current through
          each turn in amperes. Read the resulting excitation in ampere-turns
          and the field at the indicated position in the lens controls.</li>
        </ul>
        <p>The <b>Simulation</b> menu lists each calculation method directly.
        The check mark shows the active method. In either approximation, use
        <b>Configure lens models…</b> and select a component to edit its active
        parameters. For job memory limits,
        cache limits and statistics, open <b>Simulation → Performance and cache...</b>.</p>
        <p>When using either approximation, <b>High-accuracy rays</b> on the toolbar
        sets the particle count and <b>Step (mm)</b> sets the requested maximum axial
        integration step for <b>Run high-accuracy once</b>.</p>
        <p>The toolbar's <b>Coherent settings</b> button opens the mixed-wave settings
        on the <b>Electron beam</b> page. Set the grid, retained modes, propagation step
        and memory limits there. The accepted particles supply the energies.</p>
        <p>Coherent propagation requires a supported spatial potential and a usable
        CUDA device.</p>
        <p>The status bar separates current-step counts from completed workflow
        stages. Unknown work is indeterminate; only accepted output completes a
        task. After automatic optical edits, an existing coherent result refreshes
        after the latest particle frame. Previous plots remain labelled stale
        until replacement succeeds.</p>
        <h3>Calculation and reuse</h3>
        <p><b>Compute</b> applies across pages. Auto tries supported GPU work and can
        fall back to CPU; Require GPU reports a failure when the required backend is
        unavailable. Read the completed result's actual backend.</p>
        <p>In <b>Live tuning → Calculation</b>, click <b>Capture current settings</b>.
        Choose a thin lens field (T), an ideal coil current (A) or another physical control.
        Use <b>Add range</b>, enter bounds containing the current value and click <b>Start live tuning</b>.
        During a drag the current solve finishes before the latest settings are traced.
        Compatible upstream calculations are reused. Finish a comparison with appropriate ray counts and
        step-size checks. <b>Cancel calculations</b> requests cancellation while keeping
        previous complete results. See <a href="help:working_points">saved results</a>.</p>
        <p>In <b>Hard-Edge Lens FEM</b>, finish a Plan B Nanoprobe Normal or Microprobe trace first.
        Open <b>Live tuning</b> above the ray diagram and use the same steps. Currents are signed amperes.
        <b>Apply mode → Emitted rays</b> sets the launch count. The slider keeps that count, the source,
        seed, objective and aperture. Illumination edits retrace the beam with the current projection.
        An installed linear B projection also offers DL, IL, P1 and P2 using the current specimen arrivals.</p>
        <p>A manual projection is marked uncalibrated. Check the measured transfer and open-beam hits.
        An off-conjugate relay cannot supply the calibrated specimen wave transfer.
        Use <b>Calibrate</b> to return to the selected target. A new reference or method clears
        queued edits. <b>Cancel live tuning</b> drops pending edits and stops a running live job.</p>
        """,
    ),
    HelpTopic(
        "rays",
        "Ray Diagram and transverse views",
        "Follow rays from the source, inspect a selected Z and search conjugate planes.",
        ("transverse", "XY", "X-Y", "origin", "zero", "Fit beam", "source position",
         "source angle", "colour", "conjugate", "magnetic", "virtual electrons",
         "particles", "spot", "intensity", "grid", "smoothing", "fixed colour scale"),
        """
        <p><b>Where:</b> <b>Ray Diagram → Column Rays</b>, its transverse <b>Position X-Y</b>
        view, and <b>Conjugate planes</b>.</p>
        <p>For a material-field trace, select <b>Hard-Edge Lens FEM</b>
        in the <b>Simulation</b> menu. Ray Diagram shows representative particle paths
        through the selected working point, from the emitting tip to interception or
        arrival at the specimen.</p>
        <ol>
          <li>Calculate rays, then select a component or axial Z to inspect its
          cross-section.</li>
          <li>Compare the source plot with the selected-plane plot. Source colours
          track the original emission position or direction; read the colour legend.</li>
          <li>Use <b>Fit beam</b> when you want to reset the classical transverse
          scale. <b>Plot sizes…</b> changes the panel dimensions.</li>
          <li>Open <b>Conjugate planes</b> and click <b>Find conjugate planes</b>
          to pin the current reference. Select a result to inspect its Z.
          Use <b>Use selected Z</b> before starting a search from another reference.</li>
        </ol>
        <h3>Read the result</h3>
        <p>The classical transverse view keeps physical (0, 0) at the plot centre.
        Changing Z or view angle preserves this reference; Fit beam changes the scale
        without centring on a displaced beam. A displaced spot can therefore reveal
        steering rather than a display offset.</p>
        <h3>Particles and spot intensity</h3>
        <p>Use the visible <b>Display → Particles / Spot</b> control above the
        selected-plane plot. Spot deposits the absolute weights of every ray
        reaching that plane onto the chosen <b>Grid</b>, including rays omitted
        from the particle-marker display limit. Subpixel deposition shares a ray
        between neighbouring pixels. It preserves flux and first moments when
        the full deposition kernel fits inside the view.</p>
        <p>Colour means current density in <b>pA / µm²</b>, or <b>% source / µm²</b>
        if source current is unavailable. <b>Fixed colour scale</b> is enabled
        initially and keeps the first nonzero maximum across Z, result and grid
        changes. Use <b>Use current maximum</b> to deliberately reset it. Disabling
        the checkbox rescales each frame, so brightness is no longer directly
        comparable between frames.</p>
        <p><b>Display smoothing</b> is optional and initially off. It changes only
        the displayed image, not the raw deposition, physical particle count,
        all-plane current or weighted centroid. A finer grid or smoother image
        does not improve propagation accuracy or introduce coherent interference.</p>
        <p>The readout distinguishes the full-plane flux from the portion inside
        the viewport and cropped image. Weights lost to apertures remain lost;
        rays and smoothing tails outside the view are not renormalised back into
        it. The beam is never recentered on its own centroid. After settings change,
        the previous calculation is explicitly marked until updated rays arrive;
        the new result replaces the image while retaining the selected display
        controls and colour scale.</p>
        <p>Ray colours and path lines describe the displayed particle calculation.
        Virtual electrons are separately adjustable diagnostic paths. Neither is a
        coherent phase measurement. Conjugate-plane results describe first-order
        imaging geometry, including magnification and rotation; they do not establish
        transmission or diffraction intensity.</p>
        <p>See <a href="help:coherent_beam">Electron beam</a> for wave observations.</p>
        """,
    ),
    HelpTopic(
        "lens_current_scan",
        "Lens current scan and aberrations",
        "Compare the same test electrons at three FEM lens currents.",
        ("lens", "focus", "current", "FEM", "aberration", "chromatic", "pupil", "single electron"),
        """
        <p>Open <b>Ray Diagram → Lens current scan</b>. To carry over launch settings
        from <b>Single electron</b>, use the <b>Lens current scan</b> button on that page.
        Choose a round lens, a signed centre current and a
        current step. The two physical objective windings change together.
        The first scan at a new current solves the pole-piece field in the
        background. Later scans at that current reuse the saved field.</p>
        <p>The focus scan follows the central electron and two pairs launched in
        opposite directions. For each of the three currents it uses the solved
        magnetic field at that excitation, the same electrode field and the same
        initial conditions. Compare the transmitted count, the spread at the
        specimen and the axial position of the smallest measured spread. The
        waist search initially covers the last 100 mm before the specimen.
        Widen the window if the minimum occurs at its upstream edge. A minimum
        at the specimen can also occur when the rays are still converging there.</p>
        <p>Choose the multi-ring scan to test angular aberrations and add energy
        offsets to examine chromatic response. Launch angles are defined at the gun.
        The image-side analysis uses the directions of the rays that reach the
        specimen. Check the angular coverage and the fit to independent rays before
        interpreting coefficients. A clipped fan can narrow the surviving spots.</p>
        <p>Choose <b>Reference scan</b> to inspect the saved Nanoprobe Normal
        objective-lens comparison. In <b>Same electron</b>, select a launch to
        see its trajectory at all three currents. The <b>Ray Diagram</b> button
        opens those same trajectories with an adjustable projection angle.
        To refine a current, use the
        selected result as the next scan centre and reduce the step. Each
        completed scan retains its own results.</p>
        """,
    ),
    HelpTopic(
        "field_vectors",
        "Component magnetic and electric field vectors",
        "Inspect individual or combined captured fields, sections and electron force.",
        ("magnetic", "electric", "vectors", "Lorentz", "force", "stigmator",
         "hexapole", "deflector", "Wien", "section", "validity", "shared circuit", "single electron"),
        """
        <p>Open <b>Magnetic field → FEM pole-piece field</b> after a Normal trace.
        Select the traced C1/C2 currents or a +1 A test of either winding. The
        section shows the unwindowed axisymmetric field, with both poles and
        the return path present. The curve below shows axial Bz. The complete
        base instrument is available separately for reference.</p>
        <p>Open <b>Ray Diagram → Single electron</b>. Set the transverse position on the gun tip, the initial
        kinetic energy and the launch direction relative to the local surface normal.
        Choose <b>Emit one electron</b> to use the current Thin Lens, Ideal Coil or Hard-Edge Lens FEM
        column. Set the specimen in <b>Sample</b> and insert the intended detector before launching.
        For FEM, finish illumination and projector calibration first. An electron can stop at a wall,
        miss a detector or cross the specimen plane outside the material. Only a detector hit counts.</p>
        <p><b>Recorded rays…</b> selects a complete vacuum history by source ID in the active result.
        It leaves the launch controls unchanged. <b>Preview on edit</b> uses the same logic as
        <b>Emit one electron</b>. Exact repeats replay the stored path. With three nearby verified
        vacuum launches along a single parameter, the panel can interpolate within their range.
        Losses, insufficient clearance, large validation errors and missing support trigger a new trace.
        Replays and interpolated paths add no detector count. Use <b>Trace exact</b> to check a preview.
        The worker retains verified field data and unchanged transport segments until cancelled or closed.</p>
        <p>Changing the instrument or launch clears the path. Rotating the view preserves the zoom.
        <b>Fit trajectory</b> restores the full column. In FEM, <b>Show field map</b> also overlays
        the trajectory on the matching X–Z field section.</p>
        <p>For individual sources in an editable instrument, open
        <b>Magnetic field → Field diagnostics</b> and choose <b>Component field vectors</b>.</p>
        <ol>
          <li>Calculate rays to capture the instrument settings. Choose one source
          for its individual field, or check several sources for their sum.</li>
          <li>Choose magnetic B, electric E, their overlay, or electron force.
          For force, set the diagnostic electron's local kinetic energy and direction.</li>
          <li>Choose an XY, XZ or YZ section and its position, or inspect the 3D
          volume. Adjust the sampled extent and density to resolve a local component.</li>
          <li>Enable <b>Physical models</b> and adjust <b>Model opacity</b> to compare
          the field with captured coils, pole pieces and supports. <b>Fit models</b>
          frames the hardware without changing field sampling; <b>Reset view</b>
          returns to the sampled extent. Section views show material intersections;
          vectors are drawn in front of the geometry.</li>
          <li>Read source details and the valid/unknown sample counts. Changing
          instrument inputs clears the obsolete vector result. Calculate again;
          the next completed snapshot updates the view automatically.</li>
        </ol>
        <p>B is in tesla, E in volts per metre, and force in newtons. E and B have
        separate display scales and cannot be directly added. Force is
        <b>q(E + v × B)</b> with the negative electron charge. The selected energy
        is a local test condition, not the final beam energy applied everywhere
        in the accelerating gun. Selection changes this diagnostic only.</p>
        <p><b>Auto scale</b> fits each quantity to its current sampled peak.
        Select <b>Fixed scale</b> to retain references across recalculations and
        zoom for comparisons. Editing a reference selects Fixed scale;
        <b>Use current peaks</b> rescales explicitly. B is cyan, E amber, force violet.
        Hollow squares mean unavailable samples; hollow circles mean zero;
        diamonds mean nonzero vectors below the arrow display scale. Circled
        dots and crosses show positive and negative components along the named
        section-normal axis. Hover reads the actual magnitude and XYZ values.
        Dashed boxes show physical observation envelopes, not exact coil outlines.</p>
        <p>Whole-column sampling prioritises the axis, nearby off-axis fields
        and thin field sources within a 1600-point CPU budget. It reuses captured
        field providers. Unknown values remain unavailable; zero sampled values
        do not prove the whole column has no field.</p>
        <p>Physical models use the same captured configuration as the field.
        Shared hardware is drawn once. Additional child hardware is mechanical
        context only and does not add unselected fields. Material models do not
        expand field validity or turn an equivalent field into a winding-resolved solve.</p>
        <p>Shared Descan/Image-Diffraction coils count once. Saturated joint
        magnetic circuits are inseparable total fields and appear as grouped
        sources. Gun electrostatics is also a joint electrode-boundary solution;
        this view does not invent independent electrode fields.</p>
        <p>Near-axis equivalent multipoles, finite uniform deflector fields and
        imported or calculated field maps retain their own limitations. A CAD
        winding mesh does not establish a coil-resolved field solution. Unknown
        or unsupported regions are marked rather than replaced with zero.
        Passive structures contribute only through the boundaries and materials
        already represented by the selected solver. The active electrostatic
        blanker and bent post-column filter lack a supported continuous field in
        this straight-column display.</p>
        <p><a href="help:rays">Ray diagnostics</a> describes the propagation views.</p>
        """,
    ),
    HelpTopic(
        "coherent_beam",
        "Electron beam and phase plates",
        "Continue accepted particles as a declared mixed wave near the specimen.",
        ("coherence", "Calculate mixed wave", "Coherent wave", "Beam observation",
         "phase plate", "mixed state", "specimen entrance", "sampling", "previous calculation",
         "mode", "Z", "arrivals", "CUDA", "particles"),
        """
        <p><b>Where:</b> <b>Electron beam</b>, <b>Ray Diagram → Beam observation</b>,
        or the <b>Coherent wave</b> switch in <b>Transverse beam</b>.</p>
        <ol>
          <li>Calculate particles with <b>Preview</b> or <b>High accuracy</b>.
          A new physical handoff requires at least 1000 original positive-current
          source particles. Aperture losses remain part of the result.</li>
          <li>Choose a plane at the specimen entrance or downstream. Turn on
          <b>Coherent wave</b> in Transverse beam, or use <b>Calculate mixed wave</b>
          in Electron beam. A usable CUDA device is required.</li>
          <li>Use <b>Observe</b> to inspect intensity, simulated electron arrivals,
          current, one mode's phase, probability flow, angles or interactions.</li>
          <li>Move Z to request another exact observation from the same mixed state.
          Turn off <b>Coherent wave</b> to return to the recorded particle display.</li>
        </ol>
        <h3>What supplies the wave</h3>
        <p>The accepted particle snapshot owns the source, lens settings, particle
        identities, absolute weights, energies and arrival times. The program uses
        an exact solver checkpoint at the specimen upper surface, continuing a
        retained upstream checkpoint when necessary. Display interpolation is not
        used as the physical handoff. It does not emit a replacement source or
        restore current lost at apertures.</p>
        <p>A declared Gaussian mixed-state model assigns local coherence near the
        specimen. The source-image RMS and quadrature controls describe that model;
        classical trajectories do not determine unique relative source phases.
        Independent modes add intensity. They have no single combined phase.</p>
        <p>Planes upstream of the handoff show particles only. New Tip-origin wave
        calculations and saved Tip-state wave replays have been retired. Historical
        wave results remain readable.</p>
        <h3>Settings and cancellation</h3>
        <p>Mixed-wave numerical settings control the wave grid, retained modes,
        propagation step and memory independently of particle sampling. Changing
        these settings cancels the current wave request and requires a new explicit
        calculation. Instrument edits require updated particles before a new handoff.</p>
        <p>Requested, calculating and displayed Z are separate. Compatible completed
        planes can be reused; the program does not interpolate between wave images.
        Cancel or failure can retain a previous complete observation with its original Z.</p>
        <p><b>Phase plate</b> shows one executed mode's wrapped transverse phase.
        It is an observation, not inserted hardware. Changing the intensity scale,
        observation type or simulated exposure does not change the propagated fields.
        A displayed image alone does not establish source, grid or slice convergence.</p>
        """,
    ),
    HelpTopic(
        "correctors",
        "Hardware tuning and corrector channels",
        "Measure beam changes and apply local A1/A2 adjustments through physical simulator controls.",
        ("alignment", "Probe corrector", "A1", "A2", "coarse", "fine", "normal", "skew",
         "hexapole", "thickness", "field length", "spherical", "Cs", "baseline", "calibration"),
        """
        <p><b>Where:</b> <b>Hardware tuning</b>. Choose an alignment from the left
        list; the Corrector group includes <b>Hexapole probe corrector</b> and
        <b>A1 / A2 coarse and fine</b>.</p>
        <ol>
          <li>For ordinary tuning, select the hardware task and edit its available
          drives. Inspect <b>Executed beam feedback (read only)</b> at the desired Z.</li>
          <li>Use <b>Use displayed readout as baseline</b> to compare later
          completed beam measurements with that readout.</li>
          <li>For an aberration channel, choose the system and A1 or A2 coarse/fine
          channel, set <b>Calibration pupil</b> and <b>Maximum axial step</b>,
          then click <b>Calculate response</b>.</li>
          <li>Enter the requested signed normal/skew coefficient changes.
          Click <b>Calculate and apply change</b>, then inspect the measured response
          and calculate the beam observation required for your comparison.</li>
        </ol>
        <h3>Read the result</h3>
        <p>A1 describes twofold astigmatism; A2 describes threefold astigmatism.
        Coarse and fine channels use different physical drive groups.
        Their response is calibrated locally from the current simulator settings.
        It is not a manufacturer's channel map or a hardware calibration.
        Changed optics require a new response calculation.</p>
        <p>The diagnostic pupil may differ from the actual emitted beam.
        A successful local coefficient change does not establish correction across
        the full beam or a validated coherent probe.</p>
        <h3>Finite hexapole length</h3>
        <p>Effective field length and mechanical body length have different meanings.
        Changing effective length alters the distributed field action and can change
        spherical aberration as well as A2. The response also depends on strength,
        orientation and the surrounding relay optics. A field-strength setting is
        not itself a specimen-plane Cs value.</p>
        <p><a href="help:validation">Model validation</a> explains residual and
        convergence checks.</p>
        """,
    ),
    HelpTopic(
        "sample",
        "Sample and specimen interactions",
        "Add a finite specimen, import crystal data and calculate its interaction signals.",
        ("vacuum", "CIF", "MCIF", "crystal", "orientation", "zone axis", "tilt",
         "thickness", "inelastic", "material", "specimen"),
        """
        <p><b>Where:</b> <b>Sample</b>. A new sample starts as <b>Vacuum sample</b>.</p>
        <ol>
          <li>Use <b>Open CIF...</b> to import your crystal structure when material
          is required. Review the sample's dimensions and finite envelope.</li>
          <li>Set orientation using the available zone-axis or tilt controls.
          Use <b>Apply draft orientation</b> to publish a pending orientation edit.</li>
          <li>Prepare a compatible incident particle calculation with
          <b>Run high-accuracy once</b>.</li>
          <li>Click <b>Calculate sample</b> to update specimen interactions and
          downstream particle results.</li>
        </ol>
        <h3>Read the result</h3>
        <p>Dimensions, orientation and material determine which electrons meet the
        specimen and which interactions are modelled. A local structural preview
        helps inspect orientation and boundaries; it is not a calculated detector image.</p>
        <p>Importing a CIF does not select or enable coherent imaging. The simulator
        uses the supplied structure and model settings; it does not choose a reference
        material automatically. STEM frames, detector reception, EDS and energy-filter
        outputs have their own calculation controls.</p>
        <p>Continue with <a href="help:scanning">Scanning images and detectors</a>
        or <a href="help:spectroscopy">spectroscopy</a>.</p>
        """,
    ),
    HelpTopic(
        "scanning",
        "Scanning images and detectors",
        "Acquire a STEM frame, inspect detector reception and understand image-model limits.",
        ("STEM", "AC", "Descan", "raster", "HAADF", "BF", "DF", "camera",
         "screen", "4D-STEM", "projected atoms", "counts", "Poisson", "image",
         "Ronchigram", "Fit beam", "Detector blur", "sampling"),
        """
        <p><b>Where:</b> <b>Scanning Image</b> for raster acquisition;
        <b>Illuminating Image → Camera / screen</b> for recording-plane reception.</p>
        <ol>
          <li>Prepare the current incident beam with <b>Run high-accuracy once</b>
          and configure the sample.</li>
          <li>Review AC scan and Descan settings, field of view, pixel sampling
          and detector geometry. Use the scan-calibration controls when required.</li>
          <li>Enable <b>Generate STEM detector images</b> and choose the
          <b>Particle model</b>.</li>
          <li>Click <b>Calculate STEM (single frame)</b>. Inspect Geometry and Images;
          use the displayed quantity and intensity range when comparing detectors.</li>
        </ol>
        <h3>Choose the interpretation</h3>
        <p><b>Projected atoms (fast approximation)</b> uses the imported atomic
        structure, calculated probe footprint and detector acceptance for approximate
        thin-sample contrast. Its BF/DF signals do not include Bragg interference
        or channeling. <b>Material particle paths</b> uses simulated material-scattering
        trajectories.</p>
        <p>Detector positions and inner/outer collection dimensions matter. A
        detector signal does not by itself prove the plane is a diffraction focus.
        Auto contrast changes display limits, not the stored signal.</p>
        <p>For a static Camera / screen image, <b>Fit beam</b> and zoom resample
        the retained particle arrivals within the displayed area. The pixel pitch
        changes; no additional electrons are calculated. <b>Detector blur</b>
        switches between the configured screen response and ideal arrival bins.
        Total received current is for the whole receiver, even when zoomed.</p>
        <p>Particle Diffraction can show angular distributions and geometric
        distortions. It does not generate coherent Ronchigram interference.
        A physical Ronchigram requires the aberrated electron wave, an explicit
        specimen interaction and propagation to a diffraction plane.</p>
        <p>In Normal B, Microprobe and Nanoprobe each keep their C1, C2, C3 and Mini settings.
        Changing illumination retraces the new beam at the active projector currents.
        <b>Lens currents held</b> confirms that the new image uses the previous calibration.
        The accepted current and the pattern can change as rays encounter the liner or apertures.
        Use the projector selector to change between <b>Standard relay</b> and <b>Wide-field relay</b>,
        then click <b>Calibrate</b>. The illumination and main objective stay fixed.</p>
        <p>With Hard-Edge Lens FEM, select Nanoprobe, <b>Diffraction</b>, <b>Focus at screen</b> and <b>Readout → Flu screen</b>.
        On <b>Sample</b>, choose <b>Amorphous carbon</b>. Inserting the film updates the
        <b>Flu screen</b> view in Column Rays and the same exposure in
        <b>Illuminating Image → Camera / screen</b>. The Ronchigram forms as the
        incident wave passes through the film and the active diffraction optics.
        Use the <b>Sample</b> tab to change the material, thickness or film seed.
        Clear <b>Inserted</b> there to see the vacuum beam at the same lens settings.
        The ray overlay and Position X-Y remain geometric references.</p>
        <p>Switch <b>Projector</b> to <b>Imaging</b> to relay the objective image with the same
        incident beam and film. <b>Diffraction</b> relays the objective back focal plane.
        <b>Focus at</b> sets the reference for lens calibration. <b>Readout</b> selects one
        physical surface without refocusing. A receiver away from the reference plane can see
        a different scale or zero counts. Use <b>AC scan</b> with either projection to record
        the selected detector signal or camera frames at successive probe positions.</p>
        <p>The display starts with landing counts. <b>Contrast</b> changes the display limits.
        <b>Phosphor PSF</b> applies the configured screen blur to those counts.
        <b>Probe aberrations</b> measures the incident probe before the specimen.</p>
        <p>Expected counts and seeded Poisson counts describe different quantities.
        Changing their display selection does not acquire a new frame. The 4D-STEM
        area can inspect available diffraction cubes and integrate virtual annuli;
        this does not imply a newly validated full-column coherent acquisition.
        Respect any paused or unavailable model indication.</p>
        <p>For coherent source requirements, see <a href="help:coherent_beam">Electron beam</a>.</p>
        """,
    ),
    HelpTopic(
        "spectroscopy",
        "Energy Filter, EELS and EDS",
        "Calculate energy-loss and X-ray signals and inspect their associated geometry.",
        ("spectrum", "spectroscopy", "energy loss", "EELS", "EFTEM", "EDS", "X-ray",
         "energy filter", "detector", "interactions"),
        """
        <p><b>Where:</b> the <b>Energy Filter</b> and <b>EDS</b> pages.</p>
        <h3>Energy Filter</h3>
        <ol>
          <li>Assemble an energy filter and ensure the calculated electron path
          reaches its entrance.</li>
          <li>Review filter and acquisition settings, then click
          <b>Calculate energy filter</b>.</li>
          <li>Inspect <b>EELS spectrum</b> and <b>EFTEM image</b>.
          For structure, use <b>Physical Layout → Energy Filter</b>;
          for particle paths, use <b>Ray Diagram → Energy Filter rays</b>.</li>
        </ol>
        <h3>EDS</h3>
        <ol>
          <li>Configure material in Sample, prepare the incident beam and review
          the EDS acquisition and detector settings under <b>Parameters</b>.</li>
          <li>Click <b>Calculate EDS</b> and inspect <b>Spectrum</b>.</li>
          <li>For local trajectories, open <b>Interactions 3D</b> and use
          <b>Calculate detailed sample</b>. Detailed paths and the spectrum are
          separate calculations.</li>
        </ol>
        <h3>Read the result</h3>
        <p>EELS describes simulated electron energy losses; EDS describes simulated
        X-ray emission and detection. Their axes, collection geometry and acquisition
        assumptions differ. Read status and units, and recalculate after changing
        specimen or detector inputs. These are model outputs, not measured spectra
        or independently established chemical compositions.</p>
        """,
    ),
    HelpTopic(
        "working_points",
        "Working points and saved results",
        "Preserve settings and calculations, inspect compatibility and restore the intended data.",
        ("save", "load", "export", "import", "profile", "working point", "temresult",
         "temwp", "temdiag", "restore", "comparison", "archive"),
        """
        <p><b>Where:</b> <b>Live tuning → Working points</b>, the result toolbar,
        and <b>File → Settings</b>.</p>
        <ol>
          <li>Select a Working points record and read its source, assembly, mode,
          Z, compatibility and numerical-evidence columns.</li>
          <li>Use <b>Load retained data</b> to verify and load stored numbers.
          This does not run a calculation or replace the displayed result.</li>
          <li>Use <b>Restore working point</b> to restore settings and their verified
          checkpoint association. Check the status before continuing.</li>
          <li>Open <b>Advanced</b> for <b>Compare with current</b>, Pin A/Pin B
          and <b>Compare A / B</b>, or record import/export.</li>
        </ol>
        <h3>Choose what to save</h3>
        <ul>
          <li><b>Save operating profile...</b> preserves reusable instrument settings.</li>
          <li><b>Export result</b> / <b>Open result</b> use .temresult for a complete
          saved calculation and supported section continuation.</li>
          <li>Working-point Import/Export uses .temwp for the working-point record.</li>
          <li>Virtual-electron sessions use .temdiag and remain separate from
          physical result archives.</li>
        </ul>
        <h3>Read the result</h3>
        <p>Loading settings does not establish that an old result matches them.
        Inspect compatibility and captured inputs before reuse. Old complete results
        can remain visible while current inputs change. Numerical evidence is tied
        to its recorded scope, rather than to a filename or a successful load.</p>
        <p>See <a href="help:validation">validation and convergence</a>.</p>
        """,
    ),
    HelpTopic(
        "layout",
        "Physical Layout and workspace views",
        "Inspect component geometry, vacuum regions and the arrangement of your workspace.",
        ("geometry", "3D", "STEP", "CAD", "mechanical", "dimensions", "materials",
         "vacuum", "workspace", "layout", "dock", "reset"),
        """
        <p><b>Where:</b> <b>Physical Layout</b>, <b>Vacuum map</b>, and
        <b>View → Layouts</b>.</p>
        <ol>
          <li>In Physical Layout, use <b>2D</b>, <b>Rotating section</b>,
          <b>3D Parts</b> and <b>3D</b> to inspect the selected instrument.</li>
          <li>Select a component to inspect its dimensions, materials and available
          editing controls. Check whether an edit changes optical position,
          field geometry, an intercepting body or only presentation.</li>
          <li>Use <b>Vacuum map</b> to inspect the declared vacuum regions and
          their configured pressures.</li>
          <li>Arrange panels and splitters, then use <b>View → Layouts →
          Save current layout</b> or <b>Save layout as...</b>.
          <b>View → Reset workspace layout</b> restores the workspace arrangement.</li>
        </ol>
        <h3>Read the result</h3>
        <p>A workspace layout stores presentation choices; it does not restore an
        optical working point. Geometry edits can affect the physical calculation,
        so check result status afterwards.</p>
        <p>Mechanical drawings and imported shapes can contain illustrative or
        incompletely known internals. Their appearance alone does not establish a
        calibrated field. Vacuum pressures are supplied settings, not predictions
        of pumping performance.</p>
        <p>Use <b>File → Dimension definitions and evidence audit…</b> when checking
        dimension meanings and evidence. See <a href="help:instrument">component
        controls</a> and <a href="help:validation">model validation</a>.</p>
        """,
    ),
    HelpTopic(
        "validation",
        "Optical Transfer and model validation",
        "Distinguish configured models, measured simulator responses and numerical convergence.",
        ("validation", "convergence", "sampling", "mesh", "boundary", "field", "residual",
         "aberration", "Optical Transfer", "Model Inspector", "evidence", "accuracy"),
        """
        <p><b>Where:</b> <b>Optical Transfer</b>, <b>Model Inspector</b>,
        aberration views, and <b>Working points → Advanced → Sampling and Convergence</b>.</p>
        <ol>
          <li>Use Optical Transfer to inspect first-order transport, numeric details
          and mode comparisons for the selected optical configuration.</li>
          <li>In Model Inspector, select the component and inspect <b>Model checks</b>,
          <b>Magnetic circuits</b> and <b>Field validation</b>.</li>
          <li>Use <b>Check mesh and boundary</b> for the available magnetic-field
          convergence study; inspect its scope and results before exporting validation.</li>
          <li>In an aberration view, distinguish <b>Configured / inferred model</b>,
          <b>Actual incident beam</b> and <b>System residual</b>.
          Use <b>Measure system residual</b> for the current optical-model diagnostic.</li>
        </ol>
        <h3>Read the result</h3>
        <p>Configured coefficients describe selected model inputs. A system-residual
        measurement describes a finite diagnostic pupil and reference plane.
        Actual incident-beam statistics describe the executed particle population.
        These quantities answer different questions and need not agree outside their scope.</p>
        <p>Increase particle sampling and reduce integration steps independently
        when assessing numerical stability. Wave calculations also require appropriate
        spatial, energy and field sampling. A completed calculation, cache match,
        small fitted residual or passed local check does not establish whole-instrument
        accuracy. Keep unresolved and unavailable results visible in your conclusions.</p>
        <p><a href="help:correctors">Corrector channels</a> use local measured model
        responses; <a href="help:coherent_beam">phase observations</a> have additional
        sampling limits.</p>
        """,
    ),
    HelpTopic(
        "design",
        "Design Explorer and comparisons",
        "Compare captured settings and explore parameter sensitivity with explicit sweeps.",
        ("design", "experiment", "Capture A", "Capture B", "sweep", "sensitivity",
         "tolerance", "geometry candidates", "comparison"),
        """
        <p><b>Where:</b> <b>Design Explorer</b>, with <b>Design comparisons</b>
        and <b>CM / objective / scan</b> study areas.</p>
        <ol>
          <li>Set the instrument to a useful reference and click <b>Capture A</b>.</li>
          <li>Change the intended settings, then click <b>Capture B</b>.
          Inspect the captured-input and result-status differences.</li>
          <li>For a sweep, use <b>Add parameter</b>, enter a bounded range and
          choose the available measurement or tolerance settings.</li>
          <li>Click <b>Run sweep</b>. Inspect <b>Points / sensitivity</b> and
          <b>Plots / saved experiments</b>; use <b>Cancel</b> when needed.</li>
        </ol>
        <h3>Read the result</h3>
        <p>A capture records a set of inputs. It does not by itself calculate or
        validate the corresponding beam. Result and cache statuses tell you which
        evidence is available for each captured state.</p>
        <p>Sweeps show how the selected model and metric respond within the sampled
        range. Review failed or unresolved points and compare numerical settings
        before interpreting sensitivity. A favourable simulated trend is a candidate
        for further study, not evidence that a real microscope has been tuned.</p>
        <p>For durable records and comparison of complete calculations, use
        <a href="help:working_points">Working points and saved results</a>.</p>
        """,
    ),
)
