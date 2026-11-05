import { INestApplication, ValidationPipe } from '@nestjs/common';

/** Shared by main.ts and the tests: global prefix and validation. */
export function configureApp(app: INestApplication): void {
  app.setGlobalPrefix('api');
  app.useGlobalPipes(new ValidationPipe({ whitelist: true, transform: true }));
}
