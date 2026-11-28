import { createRequire } from 'node:module';
import { setFlagsFromString } from 'node:v8';
setFlagsFromString('--no-incremental-marking');
setFlagsFromString('--no-liftoff');
await createRequire(import.meta.url)('./driver.cjs').main();
