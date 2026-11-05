import { Module } from '@nestjs/common';
import { CompaniesController } from './companies/companies.controller';
import { ContactsController } from './contacts/contacts.controller';
import { DealsController } from './deals/deals.controller';
import { PipelineController } from './pipeline/pipeline.controller';
import { StoreService } from './common/store.service';

@Module({
  controllers: [CompaniesController, ContactsController, DealsController, PipelineController],
  providers: [StoreService],
})
export class AppModule {}
