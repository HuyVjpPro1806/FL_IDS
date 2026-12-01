"""Prepare NF-ToN-IoT-v2 data, tune the models and evaluate the final experiments."""
import argparse
from pathlib import Path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan','prepare','audit','doctor','tune','train','robust','results'])
    parser.add_argument('--config')
    parser.add_argument('--model',choices=['all','dnn','cnn'],default='all')
    parser.add_argument('--task',choices=['binary'],default='binary')
    parser.add_argument('--max-new',type=int)
    parser.add_argument('--scenarios',help='Optional comma-separated final scenarios.')
    parser.add_argument('--attacks', help='Comma-separated attack names (including model_replacement in experiment 2).')
    parser.add_argument('--seeds', help='Optional comma-separated final training seeds.')
    parser.add_argument('--malicious-counts', help='Experiment 2: comma-separated malicious client counts (1,...,6).')
    args = parser.parse_args()
    if args.config is None:
        name = 'robustness.json' if args.command == 'robust' else 'tuning.json'
        args.config = str(Path(__file__).resolve().parent/'configs'/name)
    import json
    experiment_config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    security_sweep = experiment_config.get('workflow') == 'security_sweep_v2'
    if security_sweep:
        import robustness_workflow as workflow
        if args.command == 'plan':
            print(json.dumps(workflow.budget(args.config), indent=2))
        elif args.command in ('prepare', 'audit'):
            print(workflow.prepare(args.config))
        elif args.command == 'results':
            print(workflow.report(args.config).to_string(index=False))
        elif args.command in ('robust', 'train'):
            c = workflow.settings(args.config)
            for model in c['models'] if args.model == 'all' else [args.model]:
                frame = workflow.run_experiments(model, args.config,
                    scenarios=args.scenarios.split(',') if args.scenarios else None,
                    attacks=args.attacks.split(',') if args.attacks else None,
                    seeds=list(map(int, args.seeds.split(','))) if args.seeds else None,
                    malicious_counts=list(map(int, args.malicious_counts.split(','))) if args.malicious_counts else None)
                print(frame[frame['test_client'].eq('pooled')].to_string(index=False))
        elif args.command == 'doctor':
            from runtime import configure
            print(configure())
        else:
            raise ValueError('Experiment 2 reuses frozen experiment 1 tuning; use configs/tuning.json to tune.')
    elif args.command == 'prepare':
        from prepare import prepare
        prepare(args.config)
    elif args.command == 'doctor':
        from runtime import configure
        print(configure())
    else:
        import notebook_workflow as workflow
        c = workflow.settings(args.config)
        if args.command == 'plan':
            import json
            print(json.dumps(workflow.budget(args.config), indent=2))
        elif args.command == 'audit':
            from prepare import verify_prepared
            m = workflow.data_manifest(c)
            verify_prepared(m,workflow.run_root(c)/'prepared',deep=True)
            print(m['audit'])
            print(workflow.split_table(args.config).to_string(index=False))
        elif args.command == 'results': print(workflow.report(args.config).to_string(index=False))
        else:
            models = c['models'] if args.model == 'all' else [args.model]
            tasks = (workflow.tuning_tasks(c,args.task) if args.command == 'tune'
                     else [args.task])
            for task in tasks:
                for model in models:
                    if args.command == 'tune':
                        print(workflow.tune(model,args.config,args.max_new,task))
                    else:
                        scenarios = args.scenarios.split(',') if args.scenarios else None
                        attacks = args.attacks.split(',') if args.attacks else None
                        seeds = list(map(int,args.seeds.split(','))) if args.seeds else None
                        print(workflow.run_experiments(model,args.config,scenarios,task,attacks,seeds).to_string(index=False))
