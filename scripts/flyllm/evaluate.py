"""
Evaluate a trained fly forecasting model from a config file and a model file, as notebooks/evaluate_fly_llm.py
does, but as a script.  It does two things with the validation data:

- Computes the validation loss of the model's single-step predictions, as training does.
- Simulates the flies open-loop: the model is given a burn-in of contextl real frames, and from then on its
  input is built from its own predictions.

Both use the config's use_autocast setting, as validation during training does.

The results go to <out dir>:

- evaluation.json: the validation loss and what was simulated.
- simulation.npz: the real and simulated tracks of all the flies.
- simulated_trajectories.png: the real and simulated trajectories, side by side.
- simulation.mp4: an animation of the real and simulated flies, only with --animate.

Run it as python -m scripts.flyllm.evaluate, or call evaluate() from Python.
"""

import argparse
import json
import logging
import os

from cluster.lsf import limit_threads_to_lsf_slots

limit_threads_to_lsf_slots()

# no display on cluster nodes, and the figures are only saved to files
os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib.pyplot as plt
import numpy as np
import torch

from apf.models import compute_loss_mixed
from apf.simulation import simulate
from flyllm.plotting import plot_arena
from flyllm.prepare import init_flyllm
from flyllm.simulation import animate_pose

LOG = logging.getLogger('scripts.flyllm.evaluate')


def compute_validation_loss(model, val_dataloader, device, config: dict) -> dict:
    """ Returns the total, discrete and continuous validation losses of model, computed as apf.training.train does. """
    val_dataset = val_dataloader.dataset
    mask = torch.nn.Transformer.generate_square_subsequent_mask(val_dataset.context_length, device=device)
    discrete_output_count = val_dataset.d_output_discrete
    continuous_output_count = val_dataset.d_output_continuous
    weight_discrete = discrete_output_count / (discrete_output_count + continuous_output_count)
    loss, loss_discrete, loss_continuous = compute_loss_mixed(
        model, val_dataloader, device, mask, weight_discrete=weight_discrete,
        use_autocast=config.get('use_autocast', False), input_gt=model.input_gt_for_training)
    return {'val': loss, 'val_discrete': loss_discrete, 'val_continuous': loss_continuous}


def agent_ids_with_data_throughout(pose_array: np.ndarray, identities: np.ndarray, start_frame: int,
                                   frame_count: int) -> np.ndarray:
    """
    Returns the indices of the agents that can be simulated over frames [start_frame, start_frame + frame_count):
    those that have data in every one of those frames, and are the same individual throughout.

    pose_array: agents x frames x pose features, nan where an agent has no data.
    identities: frames x agents, the individual id of each agent at each frame.
    """
    window_pose_array = pose_array[:, start_frame:start_frame + frame_count]
    window_identities = identities[start_frame:start_frame + frame_count]
    is_agent_missing_in_frame = np.all(np.isnan(window_pose_array), axis=-1)
    does_agent_have_data_throughout = ~np.any(is_agent_missing_in_frame, axis=1)
    is_agent_one_individual = np.all(window_identities == window_identities[0], axis=0)
    return np.nonzero(does_agent_have_data_throughout & is_agent_one_individual)[0]


def save_trajectory_figure(gt_track: np.ndarray, pred_track: np.ndarray, agent_ids: np.ndarray, burn_in: int,
                           fig_file_path: str) -> None:
    """
    Saves a figure of the real and the simulated trajectories of the simulated agents, after the burn-in.  The
    trajectory drawn is that of each agent's first keypoint.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, track, title in zip(axes, [gt_track, pred_track], ['True', 'Simulated']):
        plot_arena(ax=ax)
        for agent_id in agent_ids:
            x, y = track[agent_id, burn_in:, :, 0].T
            ax.plot(x, y, '.', markersize=1)
        ax.axis('equal')
        ax.set_title(title)
    fig.savefig(fig_file_path)
    plt.close(fig)


def evaluate(config_file_path: str, 
             model_file_path: str, 
             out_dir_path: str = '.',
             config_overrides_maybe: dict | None = None, 
             does_use_less_data: bool = False,
             start_frame: int = 1000, 
             simulated_frame_count: int = 3000, 
             does_save_animation: bool = False) -> None:
    """
    Evaluates a trained fly forecasting model on the validation data: computes its validation loss, simulates
    the flies open-loop, and writes the output files described in the module docstring to out_dir_path.

    Args:
        config_file_path: The config file.
        model_file_path: The file of the trained model.  It is unpickled, which can run arbitrary code, so only
            use model files you trust.
        out_dir_path: Directory for the output files.  Created if it doesn't exist.
        config_overrides_maybe: Config entries to override, or None for no overrides.  These also override the
            config stored in the model file.
        does_use_less_data: If True, evaluates on a small subset of the data, for quick debugging runs.
        start_frame: Frame of the validation data at which the burn-in starts.
        simulated_frame_count: How many frames to simulate after the burn-in.
        does_save_animation: If True, also saves an animation of the real and simulated flies, which is slow.

    Returns nothing: the results are the output files.  evaluation.json holds the validation loss, the indices
    of the simulated flies, whether the simulation ran to completion, and the paths of the other output files.
    """
    config_overrides = {} if config_overrides_maybe is None else config_overrides_maybe
    absolute_config_file_path = os.path.abspath(config_file_path)
    absolute_model_file_path = os.path.abspath(model_file_path)
    absolute_out_dir_path = os.path.abspath(out_dir_path)
    os.makedirs(absolute_out_dir_path, exist_ok=True)
    LOG.info(f'Writing output files to {absolute_out_dir_path}')

    # In test mode the config stored in the model file overwrites the one from the config file, overrides
    # included.  So read the config first, then apply the overrides, then do the rest of the initialization.
    # The model file holds numpy arrays (e.g. in dataset_params), which torch.load refuses with weights_only=True.
    LOG.info(f'Config overrides: {config_overrides}')
    res = init_flyllm(configfile=absolute_config_file_path, mode='test', loadmodelfile=absolute_model_file_path,
                      doinitstate=False, doinitdatasets=False, doinitmodel=False, res={}, weights_only=False)
    if not res['success']:
        raise RuntimeError('init_flyllm failed to read the config')
    res['config'].update(config_overrides)
    init_flyllm(mode='test', loadmodelfile=absolute_model_file_path, debug_uselessdata=does_use_less_data,
                doinitconfig=False, res=res, weights_only=False)
    if not res['success']:
        raise RuntimeError('init_flyllm failed')
    config = res['config']
    model = res['model']
    val_data = res['val_data']

    LOG.info('Computing the validation loss...')
    validation_loss = compute_validation_loss(model, res['val_dataloader'], res['device'], config)
    LOG.info(f'Validation loss: {validation_loss}')

    # the simulated window is the burn-in, which is real data, followed by the simulated frames
    burn_in = config['contextl']
    track_len = burn_in + simulated_frame_count
    data_frame_count = val_data['pose'].array.shape[1]
    if start_frame + track_len > data_frame_count:
        raise ValueError(f'Frames {start_frame} to {start_frame + track_len} were asked for, but the validation '
                         f'data has only {data_frame_count} frames')
    agent_ids = agent_ids_with_data_throughout(val_data['pose'].array, val_data['flyids'], start_frame, track_len)
    if len(agent_ids) == 0:
        raise ValueError(f'No fly has data in all of frames {start_frame} to {start_frame + track_len}')
    LOG.info(f'Simulating flies {agent_ids.tolist()} for {simulated_frame_count} frames, after a burn-in of '
             f'{burn_in} frames starting at frame {start_frame}...')
    gt_track, pred_track = simulate(
        dataset=res['val_dataset'],
        model=model,
        track=val_data['track'],
        pose=val_data['pose'],
        identities=val_data['flyids'],
        track_len=track_len,
        burn_in=burn_in,
        max_contextl=config['contextl'],
        agent_ids=agent_ids,
        start_frame=start_frame,
        use_autocast=config.get('use_autocast', False),
    )
    # simulate stops early if the model predicts a nan, and leaves the rest of the simulated track nan
    is_simulation_complete = not np.any(np.isnan(pred_track[agent_ids]))
    if not is_simulation_complete:
        LOG.warning('The simulation stopped early, so the simulated tracks end in nans')

    simulation_file_path = os.path.join(absolute_out_dir_path, 'simulation.npz')
    np.savez(simulation_file_path, gt_track=gt_track, pred_track=pred_track, agent_ids=agent_ids,
             start_frame=start_frame, burn_in=burn_in)
    LOG.info(f'Saved the real and simulated tracks to {simulation_file_path}')

    trajectory_figure_file_path = os.path.join(absolute_out_dir_path, 'simulated_trajectories.png')
    save_trajectory_figure(gt_track, pred_track, agent_ids, burn_in, trajectory_figure_file_path)
    LOG.info(f'Saved the trajectory figure to {trajectory_figure_file_path}')

    if does_save_animation:
        animation_file_path_maybe = os.path.join(absolute_out_dir_path, 'simulation.mp4')
        animate_pose({'Pred': pred_track.T.copy(), 'True': gt_track.T.copy()}, focusflies=agent_ids,
                     savevidfile=animation_file_path_maybe, contextl=config['contextl'])
        LOG.info(f'Saved the animation to {animation_file_path_maybe}')
    else:
        animation_file_path_maybe = None

    evaluation_file_path = os.path.join(absolute_out_dir_path, 'evaluation.json')
    evaluation_summary = {
        'config_file_path': absolute_config_file_path,
        'model_file_path': absolute_model_file_path,
        'out_dir_path': absolute_out_dir_path,
        'config_overrides': config_overrides,
        'does_use_less_data': does_use_less_data,
        'validation_loss': validation_loss,
        'start_frame': start_frame,
        'burn_in': burn_in,
        'simulated_frame_count': simulated_frame_count,
        'agent_ids': agent_ids.tolist(),
        'is_simulation_complete': is_simulation_complete,
        'simulation_file_path': simulation_file_path,
        'evaluation_file_path': evaluation_file_path,
        'trajectory_figure_file_path': trajectory_figure_file_path,
        'animation_file_path': animation_file_path_maybe,
    }
    with open(evaluation_file_path, 'w') as evaluation_file:
        json.dump(evaluation_summary, evaluation_file, indent=4)
    LOG.info(f'Saved the evaluation summary to {evaluation_file_path}')
    LOG.info('Done evaluating')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('configfile', help='config file name')
    parser.add_argument('loadmodelfile',
                        help='file of the trained model to evaluate.  It is unpickled, which can run arbitrary '
                             'code, so only use model files you trust.')
    parser.add_argument('--overrideconfig', type=json.loads, default={},
                        help='JSON dict of config entries to override, e.g. \'{"test_batch_size": 64}\'.  These '
                             'also override the config stored in the model file.')
    parser.add_argument('--debug-uselessdata', action='store_true',
                        help='evaluate on a small subset of the data, for quick debugging runs')
    parser.add_argument('--outdir', default='.', help='directory for the output files (default: .)')
    parser.add_argument('--start-frame', type=int, default=1000,
                        help='frame of the validation data at which the burn-in starts (default: 1000)')
    parser.add_argument('--simulated-frame-count', type=int, default=3000,
                        help='how many frames to simulate after the burn-in (default: 3000)')
    parser.add_argument('--animate', action='store_true',
                        help='also save an animation of the real and simulated flies, which is slow')
    args = parser.parse_args()
    if not isinstance(args.overrideconfig, dict):
        parser.error('--overrideconfig must be a JSON dict')

    logging.basicConfig(level=logging.INFO)
    evaluate(config_file_path=args.configfile, model_file_path=args.loadmodelfile, out_dir_path=args.outdir,
             config_overrides_maybe=args.overrideconfig, does_use_less_data=args.debug_uselessdata,
             start_frame=args.start_frame, simulated_frame_count=args.simulated_frame_count,
             does_save_animation=args.animate)


if __name__ == '__main__':
    main()
