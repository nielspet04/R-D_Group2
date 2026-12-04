import {validateEvent} from './contracts.ts';
import fixtures from '../../../tests/fixtures/monitoring/api-contracts.json' with {type:'json'};
Deno.test('valid shared Python/TypeScript event fixtures',()=>{for(const e of fixtures.valid)validateEvent(e)});
Deno.test('invalid shared Python/TypeScript event fixtures',()=>{for(const e of fixtures.invalid){let threw=false;try{validateEvent(e)}catch{threw=true}if(!threw)throw Error('Invalid fixture accepted: '+JSON.stringify(e))}});
Deno.test('log tails are bounded by UTF-8 bytes',()=>{
  const event={...fixtures.valid[0],kind:'log_tail',payload:{text:'λ'.repeat(8000)}};
  validateEvent(event);
  for(const text of ['x'.repeat(16001),'λ'.repeat(8001)]){
    let rejected=false;try{validateEvent({...event,payload:{text}})}catch{rejected=true}
    if(!rejected)throw Error('Oversized log accepted');
  }
});
