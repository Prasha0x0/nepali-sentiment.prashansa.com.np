import {readdirSync} from 'node:fs';
type Summary = {mean:number;sample_sd:number};
export function replications(published:Record<string,Summary>){
 const filenames=readdirSync('../results/runs');
 return Object.fromEntries(Object.entries(published).map(([name,scores])=>{
  const runs=filenames.filter(path=>path.startsWith(name+'-') && path.endsWith('.json'));
  if(!runs.length) throw Error('Missing training runs for '+name);
  return [name,{...scores,runs}];
 }));
}
