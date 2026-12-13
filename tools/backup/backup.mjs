import { solo } from './core.mjs';

export async function backup(call, args) {
  const [command, name, confirm] = args;
  const path = 'desktop/backups';
  if (command === 'list' && args.length === 1) return call(path);
  if (command === 'create' && args.length === 1) return call(path, 'POST', undefined, 900000);
  if (
    command !== 'restore' ||
    args.length !== 3 ||
    confirm !== '--replace' ||
    !/^masterrl-\d{8}T\d{9}Z-[a-z0-9-]+\.dump$/.test(name)
  )
    throw Error(
      'Use list, create, or restore NAME --replace. A restore replaces the Solo database.',
    );
  if (!(await call(path)).items.some((item) => item.name === name))
    throw Error('Choose a listed backup.');
  if ((await call('desktop/activity')).running.length)
    throw Error('Wait for all jobs to stop before restoring.');
  const result = await call(path + '/' + name + '/restore', 'POST', undefined, 900000);
  if (!result.safety_backup || result.restored !== name)
    throw Error('Check the backup list before trying again.');
  return result;
}

if (import.meta.main) {
  const result = await backup(solo(), process.argv.slice(2));
  console.log(JSON.stringify(result));
  if (result.restart_required) console.error('Quit and reopen MasterRL now.');
}
