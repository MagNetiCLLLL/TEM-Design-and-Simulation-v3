# A single electron through the selected column

See [exact-launch timings and 100,000-electron batch checks](batches/README.md) for Thin Lens and Ideal Coil, including the new **Trace in batches** action.

Open **Ray Diagram → Column Rays** and choose the method and optics. Set the material in **Sample** and choose the physical receiver. In FEM, wait for a completed illumination and projector calibration. Open **Single electron**, set the tip position, kinetic energy and local launch angles, then choose **Emit one electron**. **Fit trajectory** reveals the full instrument. Rotating the view preserves both zoom ranges.

A green circle marks emission. The diamond marks the actual endpoint. Yellow dashed lines locate apertures. The plot keeps downstream hardware visible when an electron stops early. The trajectory itself ends at the first stop. A detector contributes one count only when this electron hits its active surface. A central hole, a wall and numerical loss outside the carbon calculation bandwidth contribute zero. An individual diagnostic launch has no assigned beam current.

## Replaying, previewing and checking one electron

* **Recorded rays…** shows the available detector arrivals in the current vacuum calculation. Choose a source ID to display its recorded coordinates from the tip through the detector. The display leaves the five launch controls untouched. Missing histories, stale settings, scattered branches, incompatible receivers and failed joins are excluded. The population stores many more endpoints than complete display paths.
* **Emit one electron** first checks the current session's exact trajectory history. For a new launch the panel tries local interpolation, then starts a fresh exact trace if needed. **Preview on edit** does this automatically after 45 ms without another committed edit. Use **Trace exact** at any time to bypass both trajectory replay and interpolation.
* The recent history holds at most 192 trajectories and 128 MiB of coordinates per panel. It cannot turn a display path or an interpolated curve into a new electron count. Zooming into a cached curve redraws from its full coordinate array.
* Interpolation requires three successful vacuum launches along one control. The other four values and the column identity must match. For example, trace X = 0.110, 0.120 and 0.130 nm, then try X = 0.115 nm without moving anything else. The middle launch is checked against the outer two in physical Z. The preview uses the nearest bracketing pair. Its displayed validation residual describes the training check and does not bound the error of a new launch.
* The largest permitted total training spans are 0.25 nm in X or Y, 0.10 eV in energy, 0.5° in polar angle and 5° in azimuth. A missing bracket, known loss or changed destination, a material interaction, an uncertain bore or receiver edge, a clearance of 2 µm or less, or a failed error check sends the request to the solver. No extrapolation across angle wrapping is performed.
* A serial worker retains private field data and checkpoints. The editor verifies gun dependencies and the executed optical actions or field support before resuming. A downstream coil's upstream tail can invalidate the gun calculation. FEM can retain the incident ray before specimen interaction and the held projector field separately. Editing an input invalidates the displayed result. Cancelling a running solve discards the worker. Closing the window stops it and releases its data.
* The Ideal Coil dynamic sampler caches local order-16 regular solid harmonics of the original winding vector potential and evaluates the analytical curl. It combines these unit fields with instantaneous current and current derivative at the RK stages. Outside the certified vacuum expansion radius it evaluates the original winding sum. The RK step and the column and EELS FEM meshes are unchanged.

See [measured response, held-out errors and test conditions](preview/README.md).

## Windows GUI verification

Each link opens a full native Qt window captured after the worker returned. The [records](verification.json) give launch parameters, path hashes, specimen-plane coordinates, inserted receivers, endpoints, count flags and mesh identities. All distances in the table are measured along the column from the tip.

| Column | Illumination | Imaging | Diffraction |
| --- | --- | --- | --- |
| Thin Lens | Nanoprobe Normal | [DF, 2804.15 mm](thin-nano_probe-imaging.png) | [BF, 2874.15 mm](thin-nano_probe-diffraction.png) |
| Thin Lens | Microprobe | [DF, 2804.15 mm](thin-micro_probe-imaging.png) | [BF, 2874.15 mm](thin-micro_probe-diffraction.png) |
| Ideal Coil | Nanoprobe Normal | [BF, 2874.15 mm](coil-nano_probe-imaging.png) | [BF, 2874.15 mm](coil-nano_probe-diffraction.png) |
| Ideal Coil | Microprobe | [BF, 2874.15 mm](coil-micro_probe-imaging.png) | [BF, 2874.15 mm](coil-micro_probe-diffraction.png) |
| Hard-Edge FEM | Nanoprobe Normal | [Screen, 3314.15 mm](hard_edge_lens_fem-nano_probe-imaging.png) | [Screen, 3314.15 mm](hard_edge_lens_fem-nano_probe-diffraction.png) |
| Hard-Edge FEM | Microprobe | [Screen, 3314.15 mm](hard_edge_lens_fem-micro_probe-imaging.png) | [Screen, 3314.15 mm](hard_edge_lens_fem-micro_probe-diffraction.png) |

The twelve vacuum launches use 0.3 eV initial kinetic energy, Y = 0 and azimuth = 0°. The editor launch uses X = 0.1 nm and polar angle 0.01°. The FEM launch uses X = 0.2 nm and polar angle 0.1°. The toolbar starts imaging and the page button starts diffraction. Each check compares the plotted Z array with the returned path. Changing the projection, illumination, method, holder or receiver clears the previous path. A cancellation test switched from Thin Lens to Ideal Coil during an emission and checked that no curve or marker returned. A late result must also match the original request and the current settings.

### What identical traces mean

* Thin Lens uses the active thin planes. The installed Microprobe choice has no dedicated thin working point for this assembly. It preserved the current illumination settings. For a given projection the Nanoprobe and Microprobe test rays therefore coincide. The imaging preset focuses at the camera reference with the planar receivers retracted. The inserted DF intercepted this particular ray first.
* Ideal Coil uses the current winding geometry, signed currents, time-dependent deflectors and captured electric potential. This installation retained the same winding settings across the four selections. All four runs produced the same 48,980 positions and reached BF. They took 712–717 s per electron when run concurrently on this workstation, including the gun. Matching coordinates are expected under unchanged drives. These tests establish routing and state inheritance only. They do not establish separate optical calibrations or resolving power.
* The FEM column used the two B dual-gap illumination settings. The 100,000-launch calibrations reused verified gun exits. The new illumination calculations delivered 76,584 Nanoprobe and 87,500 Microprobe rays to the specimen. Each manual launch was calculated separately from the tip. The GUI paired 50 mm diffraction with 50,000× imaging. For each illumination the first 34,395 XYZ samples through the specimen plane were identical in diffraction and imaging. The physical readout is independent of the calibration plane where the Nanoprobe readout selector is available. The other configurations follow the selected receiver plane.

## Deliberate changes

1. In Thin Lens Microprobe diffraction, reducing the C2 equivalent field from 0.11197052688414391 T to 99% of that value left every recorded coordinate upstream of 650 mm unchanged. The [BF endpoint](thin-micro_probe-diffraction-c2.png) moved by 2.219 µm. With the same modified field, shifting the aperture by +1 mm in X [stopped the electron at 765 mm](thin-micro_probe-diffraction-stop.png). There was no specimen crossing or detector hit.
2. With a [silicon specimen and camera](thin-micro_probe-imaging-silicon.png), the axial Thin Lens launch crossed the specimen plane at about (+22.55, +12.27) nm. That point lay outside the initial 10 nm square. A 100 nm square intercepted the beam. The path in silicon was 5.00000027 nm, the sampled channel was zero loss and the camera recorded one electron at 2986.65 mm. Only the camera was inserted in this check.
3. The [FEM carbon check](hard_edge_lens_fem-nano_probe-imaging-carbon.png) retained Nanoprobe imaging, inserted 4 nm amorphous carbon with seed 731 in the shared holder and switched the physical readout to the camera without refocusing the projector. The sampled elastic channel retained the incident direction. The electron hit the camera at 3586.65 mm.

These changes were made in private test sessions. They do not change the delivered instrument defaults.

## Physics and limits

The editors restore a checked instrument snapshot in an isolated process. Both use the physical gun and their existing transport plans. Thin Lens uses its thin actions. Ideal Coil retains the Lorentz RK4 steps, including the default 0.05 mm maximum step, winding quadrature, induction and material contacts. An aligned single-particle CPU path reuses the winding bases. Unsupported poses, domains or backends keep the native sampler. The editor specimen model samples projected elastic scattering and inelastic channels over the intersected material, including support interception. The displayed path represents one diagnostic history.

Hard-Edge FEM checks the incident field, working point and projection receipt before emission. The specimen exit direction and kinetic energy initialize the held projector, including the selected aperture settings. The carbon film samples an elastic multislice momentum-transfer channel for the incident direction. It does not simulate inelastic losses. Repeating the same launch and sample uses a reproducible scattering seed. A single electron cannot establish coherent image or diffraction contrast. The separate EELS workflow remains unchanged. The column, projector and EELS meshes were checked without remeshing, changing partitions or changing interpolation rules.

## Repeat the checks

Run from the repository root on Windows with the project environment. Each output directory must be new. The checks exercise the Qt controls and actual worker processes. Automatic many-electron previews are suppressed for the two editors. The windows render without taking desktop focus.

```powershell
$env:PYTHONPATH = "src;."
$python = ".venv/Scripts/python.exe"
$check = "tools/nanoprobe_total_field/check_single_electron_gui.py"
foreach ($method in "thin", "coil", "hard_edge_lens_fem") {
    foreach ($probe in "nano_probe", "micro_probe") {
        $extra = @()
        if (($method -eq "thin" -and $probe -eq "micro_probe") -or
            ($method -eq "hard_edge_lens_fem" -and $probe -eq "nano_probe")) {
            $extra = @("--specimen")
        }
        & $python $check --method $method --probe $probe --output "tmp/single-$method-$probe" @extra
        if ($LASTEXITCODE) { throw "GUI verification failed" }
    }
}
```

The helper also writes the full coordinates as local NumPy arrays. The C2 field and aperture offsets above are separate manual controls. They can be repeated from the same Thin Lens diffraction setup.
