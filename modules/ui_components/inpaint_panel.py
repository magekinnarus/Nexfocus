import gradio as gr
import modules.config
import modules.flags as flags
from modules.flux_fill_surface import FLUX_FILL_INPAINT_ROUTE_CHOICES

def build_reference_guidance_accordion(prefix: str) -> dict:
    """Collapsed, default-off Reference Guidance controls (SDXL Inpaint/Outpaint only).

    ``prefix`` is ``inpaint_ref`` or ``outpaint_ref``; result keys follow the
    parameter registry (``{prefix}_image``, ``{prefix}_detail_enabled`` ...).
    The reference image is a dedicated slot, not a ControlNet slot.
    """
    results = {}
    with gr.Accordion('Reference Guidance', open=False):
        gr.Markdown(
            'Holds BB + optional 3D render detail through the run (SDXL only, no ControlNet model loaded). '
            'Drop a BB-sized image below for Step A; Step B can run with or without a reference image.'
        )
        gr.HTML(
            f'<nex-image-slot id="{prefix}_image_slot" '
            f'data-bridge-id="{prefix}_image_bridge" '
            f'data-upload-mode="api" '
            f'data-path-field-id="{prefix}_image_path" '
            f'data-workspace-field-id="{prefix}_workspace_id" '
            f'data-label="Reference Image" '
            f'data-placeholder="Drop or upload a BB-sized reference image (optional; Step A)"></nex-image-slot>'
        )
        results[f'{prefix}_image_bridge'] = gr.Image(
            label='Reference Image',
            sources='upload',
            type='filepath',
            show_label=False,
            elem_id=f'{prefix}_image_bridge',
            elem_classes=['nex-image-slot-bridge'],
        )
        results[f'{prefix}_image'] = gr.Textbox(
            value='', visible=True, show_label=False, container=False,
            elem_id=f'{prefix}_image_path', elem_classes=['inpaint-hidden-mask-field'],
        )
        results[f'{prefix}_workspace_id'] = gr.Textbox(
            value='', visible=True, show_label=False, container=False,
            elem_id=f'{prefix}_workspace_id', elem_classes=['inpaint-hidden-mask-field'],
        )
        results[f'{prefix}_detail_enabled'] = gr.Checkbox(label='Inject Reference Detail (Step A)', value=False)
        results[f'{prefix}_detail_levels'] = gr.Slider(
            label='Detail Cutoff (Wavelet Levels)', minimum=1, maximum=7, step=1, value=4)
        results[f'{prefix}_detail_strength'] = gr.Slider(
            label='Detail Strength', minimum=0.0, maximum=2.0, step=0.05, value=1.0)
        results[f'{prefix}_pull_enabled'] = gr.Checkbox(label='Per-Step Reference Pull (Step B)', value=False)
        results[f'{prefix}_pull_strength'] = gr.Slider(
            label='Pull Strength', minimum=0.0, maximum=1.0, step=0.05, value=0.5)
        results[f'{prefix}_pull_fade_exponent'] = gr.Slider(
            label='Pull Fade Exponent', minimum=0.0, maximum=8.0, step=0.25, value=2.0)
        results[f'{prefix}_pull_stop_at'] = gr.Slider(
            label='Pull Stop At', minimum=0.0, maximum=1.0, step=0.05, value=0.5)
    return results


def build_inpaint_tab():
    """
    Builds the Inpaint tab (Advanced section): engine, strength, field, etc.
    
    Returns:
        dict: Gradio components mapping name to instance.
    """
    results = {}

    results['debugging_inpaint_preprocessor'] = gr.Checkbox(label='Debug Inpaint Preprocessing', value=False)
    results['inpaint_disable_initial_latent'] = gr.Checkbox(label='Disable initial latent in inpaint', value=False)
    results['inpaint_engine'] = gr.Dropdown(
        label='Inpaint Engine',
        value=modules.config.default_inpaint_engine_version,
        choices=flags.inpaint_engine_versions,
        info='Supported SDXL inpaint patch route. `v2.6` is the only active inpaint model; `None` disables the patch route.'
    )
    results['inpaint_route'] = gr.Dropdown(
        label='Inpaint Route',
        value=modules.config.default_inpaint_route,
        choices=FLUX_FILL_INPAINT_ROUTE_CHOICES,
        info='Choose the SDXL inpaint pipeline or the Flux Fill route.'
    )
    results['inpaint_strength'] = gr.Slider(
        label='Inpaint Denoising Strength',
        minimum=0.0, maximum=1.0, step=0.001, value=0.5,
        info='Same as the denoising strength in A1111 inpaint.'
    )
    results['inpaint_erode_or_dilate'] = gr.Slider(
        label='Mask Erode or Dilate',
        minimum=-64, maximum=64, step=1, value=0,
        info='Positive value will make white area in the mask larger, negative value will make white area smaller. (default is 0, always processed before any mask invert)'
    )


    results.update(build_reference_guidance_accordion('inpaint_ref'))

    # Event bindings that depend on components from other tabs
    # (Removed advanced masking toggle binding)


    return results
