import { Body, Controller, Delete, Get, HttpCode, Param, Post, Put, Query } from '@nestjs/common';
import { Contact } from '../common/models';
import { ParseIdPipe, matches } from '../common/parse-id.pipe';
import { StoreService } from '../common/store.service';
import { CreateContactDto, UpdateContactDto } from './contact.dto';

@Controller('contacts')
export class ContactsController {
  constructor(private readonly store: StoreService) {}

  @Get()
  list(@Query('q') q?: string): Contact[] {
    return [...this.store.contacts.values()].filter((c) => matches(c.name, q) || matches(c.email, q));
  }

  @Post()
  create(@Body() dto: CreateContactDto): Contact {
    this.store.checkCompanyRef(dto.companyId);
    const contact: Contact = {
      id: this.store.nextId('contacts'),
      name: dto.name,
      email: dto.email ?? null,
      phone: dto.phone ?? null,
      companyId: dto.companyId ?? null,
    };
    this.store.contacts.set(contact.id, contact);
    return contact;
  }

  @Get(':id')
  get(@Param('id', ParseIdPipe) id: number): Contact {
    return this.store.requireContact(id);
  }

  @Put(':id')
  update(@Param('id', ParseIdPipe) id: number, @Body() dto: UpdateContactDto): Contact {
    const contact = this.store.requireContact(id);
    this.store.checkCompanyRef(dto.companyId);
    if (dto.name !== undefined) contact.name = dto.name;
    if (dto.email !== undefined) contact.email = dto.email;
    if (dto.phone !== undefined) contact.phone = dto.phone;
    if (dto.companyId !== undefined) contact.companyId = dto.companyId;
    return contact;
  }

  @Delete(':id')
  @HttpCode(204)
  remove(@Param('id', ParseIdPipe) id: number): void {
    this.store.requireContact(id);
    this.store.contacts.delete(id);
    for (const deal of this.store.deals.values()) if (deal.contactId === id) deal.contactId = null;
  }
}
